use crate::bitmap_utilities::BitmapUtilities;
use crate::ga::chromosome::Chromosome;
use crate::pnn_lab_quantizer::PnnLabQuantizer;
use rand::{rngs::StdRng, SeedableRng, RngExt};
use std::collections::HashMap;
use std::f32::consts::PI;
use std::fmt;
use std::sync::{Arc, RwLock};
use crate::trait_rs::Ditherable;

#[derive(Clone)]
pub struct PnnLabGaQuantizer {
	m_pq: PnnLabQuantizer,
	pixels_list: Vec<Vec<u32>>,
	bitmap_widths: Vec<u32>,
	n_max_colors: u32,
	ratio_x: f32,
	ratio_y: f32,
	min_ratio: f32,
	max_ratio: f32,
	dp: f32,
	objectives: Vec<f32>,
	converted_objectives: Vec<f32>,
	fitness: f32,
	fitness_map: Arc<RwLock<HashMap<String, Vec<f32>>>>,
}

impl fmt::Display for PnnLabGaQuantizer {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(
			f,
			"An adaptation of fast pairwise nearest neighbor based parallel genetic algorithm"
		)
	}
}

fn randrange(rng: &mut StdRng, min: f32, max: f32) -> f32 {
	let f: f32 = rng.random_range(0.0_f32..1.0_f32);
	min + f * (max - min)
}

fn seed_from_frames(frames: &[ril::Image<ril::Rgba>], bitmap_widths: &[u32]) -> u64 {
	if let Some(first) = frames.first() {
		(first.width() as u64).wrapping_mul(first.height() as u64)
	} else if let Some(&w) = bitmap_widths.first() {
		w as u64
	} else {
		0
	}
}

impl PnnLabGaQuantizer {
	pub fn new(
		mut pq: PnnLabQuantizer,
		frames: &[ril::Image<ril::Rgba>],
		mut bitmap_widths: Vec<u32>,
		n_max_colors: u32,
	) -> Self {
		let mut pixels_list = Vec::with_capacity(frames.len());
		if !pq.is_ga() {
			for img in frames {
				let pixels = pq.grab_pixels(img).unwrap();
				pixels_list.push(pixels);
				bitmap_widths.push(img.width());
			}
		}

		let seed = seed_from_frames(frames, &bitmap_widths);
		let mut init_rng = StdRng::seed_from_u64(seed);
		let _ = &mut init_rng;

		let min_ratio = if pq.has_alpha() || n_max_colors < 64 {
			0.0111
		} else {
			0.85
		};
		let max_ratio = (n_max_colors as f32 / if n_max_colors < 64 { 400.0 } else { 50.0 }).min(1.0);
		let dp = if max_ratio < 0.1 { 10000.0 } else { 100.0 };

		let mut instance = Self {
			m_pq: PnnLabQuantizer::from_quantizer(&pq),
			pixels_list,
			bitmap_widths,
			n_max_colors,
			ratio_x: 0.5,
			ratio_y: 0.5,
			min_ratio,
			max_ratio,
			dp,
			objectives: vec![0.0; 4],
			converted_objectives: Vec::new(),
			fitness: f32::NEG_INFINITY,
			fitness_map: Arc::new(RwLock::new(HashMap::new())),
		};

		if !instance.m_pq.is_ga() {
			instance.calculate_fitness();
		}
		instance
	}

	fn get_ratio_key(&self) -> String {
		let x_part = (self.ratio_x * self.dp) as i32;
		let difference = (self.ratio_x - self.ratio_y).abs();

		if difference <= 0.0000001 {
			x_part.to_string()
		} else {
			let y_part = (self.ratio_y * self.dp * 100.0) as i32;
			format!("{};{}", x_part, y_part)
		}
	}

	fn find_by_ratio_key(&self, ratio_key: &str) -> Option<Vec<f32>> {
		self.fitness_map.read().ok()?.get(ratio_key).cloned()
	}

	pub fn calculate_fitness(&mut self) {
		let ratio_key = self.get_ratio_key();
		if let Some(objectives) = self.find_by_ratio_key(&ratio_key) {
			self.fitness = -objectives.iter().sum::<f32>();
			self.objectives = objectives;
			return;
		}

		self.m_pq.set_ratio(self.ratio_x, self.ratio_y);
		let mut palette = vec![ril::Rgba::default(); self.n_max_colors as usize];
		let mut max_colors = self.n_max_colors;

		if self.pixels_list.is_empty() || self.pixels_list.iter().all(|p| p.is_empty()) {
			panic!("list is empty so cannot calculate fitness");
		}
		self.m_pq.pnnquan(&self.pixels_list[0], &mut palette, &mut max_colors);

		let mut errors = vec![0.0f32; 4];
		let max_error = if self.max_ratio < 0.1 { 0.5 } else { 0.0625 };

		let total_length: usize = self.pixels_list.iter().map(|p| p.len()).sum();
		let p_val = if self.m_pq.has_alpha() { 2.5 } else { 3.0 };

		for pixels in &self.pixels_list {
			for (i, &argb) in pixels.iter().enumerate() {
				let lab1 = self.m_pq.get_lab(argb);
				let q_idx = self.m_pq.dither_color_index(&palette, argb, i as i32);
				let q_argb = palette[q_idx as usize];
				let r = q_argb.r as u32;
				let g = q_argb.g as u32;
				let b = q_argb.b as u32;
				let a = q_argb.a as u32;
				let q_rgba_mapped = (a << 24) | (r << 16) | (g << 8) | b;
				let lab2 = self.m_pq.get_lab(q_rgba_mapped);

				if self.m_pq.has_alpha() {
					errors[0] += BitmapUtilities::sqr(lab2.l - lab1.l);
					errors[1] += BitmapUtilities::sqr(lab2.a - lab1.a);
					errors[2] += BitmapUtilities::sqr(lab2.b - lab1.b);

					let alpha = ((argb >> 24) & 0xFF) as f32;
					errors[3] += BitmapUtilities::sqr(a as f32 - alpha);
				} else {
					errors[0] += (lab2.l - lab1.l).abs();
					errors[1] += (BitmapUtilities::sqr(lab2.a - lab1.a) + BitmapUtilities::sqr(lab2.b - lab1.b)).sqrt();
				}
			}
		}

		let mut fitness = 0.0f32;
		for err in errors.iter_mut() {
			*err /= max_error * total_length as f32;
			*err = err.powf(p_val);
			fitness -= *err;
		}

		self.objectives = errors.clone();
		self.fitness = fitness;

		if let Ok(mut map) = self.fitness_map.write() {
			map.insert(ratio_key, self.objectives.clone());
		}
	}

	fn rotate_left(rng: &mut StdRng, u: f32, v: f32, min_ratio: f32, max_ratio: f32) -> f32 {
		let theta = PI * randrange(rng, min_ratio, max_ratio);
		let mut result = u * theta.sin() + v * theta.cos();
		if result <= min_ratio || result >= max_ratio {
			result = min_ratio + (min_ratio % (max_ratio - min_ratio));
		}
		result
	}

	fn rotate_right(rng: &mut StdRng, u: f32, v: f32, min_ratio: f32, max_ratio: f32) -> f32 {
		let theta = PI * randrange(rng, min_ratio, max_ratio);
		let mut result = u * theta.cos() - v * theta.sin();
		if result <= min_ratio || result >= max_ratio {
			result = max_ratio - (min_ratio % (max_ratio - min_ratio));
		}
		result
	}

	const MUTATION_STDDEV_RATIO: f32 = 0.15;
	fn box_muller(rng: &mut StdRng, value: f32, min_ratio: f32, max_ratio: f32) -> f32 {
		let mut u1 = randrange(rng, 0.0_f32, 1.0_f32);
		let u2 = randrange(rng, 0.0_f32, 1.0_f32);

		if u1 < 1e-9_f32 {
			u1 = 1e-9_f32;
		}

		let pure_box_muller = (-2.0_f32 * u1.ln()).sqrt() * (2.0_f32 * PI * u2).cos();
		let stddev = (max_ratio - min_ratio) * Self::MUTATION_STDDEV_RATIO;

		let mut result = value + pure_box_muller * stddev;
		if result < min_ratio {
			result = min_ratio;
		} else if result > max_ratio {
			result = max_ratio;
		}
		result
	}

	pub fn set_ratio(&mut self, ratio_x: f32, ratio_y: f32) {
		let diff = (ratio_x - ratio_y).abs();
		let ry = if diff <= self.min_ratio.abs() {
			ratio_x
		} else {
			ratio_y
		};
		self.ratio_x = ratio_x.clamp(self.min_ratio, self.max_ratio);
		self.ratio_y = ry.clamp(self.min_ratio, self.max_ratio);
	}

	pub fn get_result_string(&self) -> String {
		if (self.ratio_x - self.ratio_y).abs() <= 1e-7 {
			format!("{:.6}", self.ratio_x)
		} else {
			format!("{:.6}, {:.6}", self.ratio_x, self.ratio_y)
		}
	}

	pub fn quantize_image(&mut self, total_frames: u32, dither: bool) -> Vec<Vec<u8>> {
		let mut bytes_list = Vec::with_capacity(total_frames as usize);

		if self.pixels_list.is_empty() {
			return bytes_list;
		}

		let mut palette = vec![ril::Rgba::default(); self.n_max_colors as usize];
		self.m_pq.pnnquan(&self.pixels_list[0], &mut palette, &mut self.n_max_colors);

		for (frame_idx, pixels) in self.pixels_list.iter().enumerate() {
			let width = self
				.bitmap_widths
				.get(frame_idx)
				.copied()
				.unwrap_or(pixels.len() as u32)
				.max(1);
			let height = (((pixels.len() as u32) + width - 1) / width).max(1);

			let frame_bytes = self.m_pq.quantize_frame_bytes(
				pixels,
				width,
				height,
				&palette,
				&mut self.n_max_colors,
				frame_idx as u32,
				dither,
			);
			bytes_list.push(frame_bytes);
		}

		bytes_list
	}
}

impl Chromosome<PnnLabGaQuantizer> for PnnLabGaQuantizer {
	fn fitness(&self) -> f32 {
		self.fitness
	}

	fn objectives(&self) -> &[f32] {
		&self.objectives
	}

	fn converted_objectives(&self) -> &[f32] {
		&self.converted_objectives
	}

	fn converted_objectives_mut(&mut self) -> &mut [f32] {
		&mut self.converted_objectives
	}

	fn resize_converted_objectives(&mut self, len: usize) {
		if self.converted_objectives.len() != len {
			self.converted_objectives = vec![0.0; len];
		}
	}

	fn make_new_from_prototype(&self) -> Self {
		Self {
			m_pq: PnnLabQuantizer::from_quantizer(&self.m_pq),
			pixels_list: self.pixels_list.clone(),
			bitmap_widths: self.bitmap_widths.clone(),
			n_max_colors: self.n_max_colors,
			ratio_x: 0.5,
			ratio_y: 0.5,
			min_ratio: self.min_ratio,
			max_ratio: self.max_ratio,
			dp: self.dp,
			objectives: vec![0.0; 4],
			converted_objectives: Vec::new(),
			fitness: f32::NEG_INFINITY,
			fitness_map: Arc::clone(&self.fitness_map),
		}
	}

	fn make_child_from_prototype(&self, rng: &mut StdRng) -> Self {
		let mut child = self.make_new_from_prototype();
		let mut min_ratio_2 = 2.0_f32 * self.min_ratio;
		if min_ratio_2 > 1.0_f32 {
			min_ratio_2 = 0.0_f32;
		}
		let ratio_x = randrange(rng, self.min_ratio, self.max_ratio);
		let ratio_y = if ratio_x < min_ratio_2 {
			randrange(rng, self.min_ratio, self.max_ratio)
		} else {
			ratio_x
		};
		child.set_ratio(ratio_x, ratio_y);
		child.calculate_fitness();
		child
	}

	fn crossover(&self, mother: &Self, _n_points: usize, probability: f32, rng: &mut StdRng) -> Self {
		let child = self.make_child_from_prototype(rng);
		if (rng.random_range(0..100) as f32) <= probability {
			return child;
		}

		let ratio_x = Self::rotate_right(
			rng,
			self.ratio_x,
			mother.ratio_y,
			self.min_ratio,
			self.max_ratio,
		);
		let ratio_y = Self::rotate_left(
			rng,
			self.ratio_y,
			mother.ratio_x,
			self.min_ratio,
			self.max_ratio,
		);

		let mut crossed = child;
		crossed.set_ratio(ratio_x, ratio_y);
		crossed.calculate_fitness();
		crossed
	}

	fn mutation(&mut self, _mutation_size: usize, probability: f32, rng: &mut StdRng) {
		if (rng.random_range(0..100) as f32) > probability {
			return;
		}

		let mut ratio_x = self.ratio_x;
		let mut ratio_y = self.ratio_y;
		if randrange(rng, 0.0_f32, 1.0_f32) > 0.5_f32 {
			ratio_x = Self::box_muller(rng, ratio_x, self.min_ratio, self.max_ratio);
		} else {
			ratio_y = Self::box_muller(rng, ratio_y, self.min_ratio, self.max_ratio);
		}

		self.set_ratio(ratio_x, ratio_y);
		self.calculate_fitness();
	}

	fn dominates(&self, other: &Self) -> bool {
		let mut better_in_any = false;
		for (a, b) in self.objectives.iter().zip(other.objectives.iter()) {
			if a > b {
				// 'self' has a higher error than 'other' in this objective, so it cannot dominate
				return false;
			}
			if a < b {
				better_in_any = true;
			}
		}
		better_in_any
	}
}
