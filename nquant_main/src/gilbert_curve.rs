/* Generalized Hilbert ("gilbert") space-filling curve for rectangular domains of arbitrary (non-power of two) sizes.
Copyright (c) 2023-2026 Miller Cy Chan
* A general rectangle with a known orientation is split into three regions ("up", "right", "down"), for which the function calls itself recursively, until a trivial path can be produced. */

use std::collections::VecDeque;
use crate::bitmap_utilities::BitmapUtilities;
use crate::blue_noise::BlueNoise;
use crate::cielab_convertor::CielabConvertor;
use crate::trait_rs::Ditherable;

#[derive(Clone)]
pub struct ErrorBox {
	pub y_diff: f64,
	p: [f32; 4],
}

impl ErrorBox {
	pub fn new() -> Self {
		Self { y_diff: 0.0, p: [0.0; 4] }
	}

	pub fn from_color(c: &ril::Rgba) -> Self {
		Self {
			y_diff: 0.0,
			p: [c.r as f32, c.g as f32, c.b as f32, c.a as f32],
		}
	}

	pub fn len(&self) -> usize {
		self.p.len()
	}
}

impl std::ops::Index<usize> for ErrorBox {
	type Output = f32;
	fn index(&self, index: usize) -> &Self::Output {
		&self.p[index]
	}
}

impl std::ops::IndexMut<usize> for ErrorBox {
	fn index_mut(&mut self, index: usize) -> &mut Self::Output {
		&mut self.p[index]
	}
}

fn insert_error_in_order(queue: &mut VecDeque<ErrorBox>, element: ErrorBox) {
	let pos = queue
		.iter()
		.position(|existing| existing.y_diff < element.y_diff)
		.unwrap_or(queue.len());
	queue.insert(pos, element);
}

pub struct GilbertCurve<'a> {
	width: u32,
	height: u32,
	pixels: &'a [u32],
	palette: &'a [ril::Rgba],
	q_pixels: &'a mut [u16],
	ditherable: &'a dyn Ditherable,
	saliencies: Option<&'a [f32]>,
	weight: f32,
	frame_index: u32,
	dither: bool,
	m_enforced_dither: bool,
	m_has_alpha: bool,
	sorted_by_y_diff: bool,
	base_spread: f32,
	beta: f32,
	dither_max: u8,
	dither_max_const: u8,
	weights: Vec<f32>,
	error_deque: VecDeque<ErrorBox>,
	margin: i32,
	n_max_color: usize,
}

impl<'a> GilbertCurve<'a> {
	const BLOCK_SIZE: f32 = 343.0;

	fn to_u8_clamped(val: f32) -> u8 {
		val.clamp(0.0, 255.0) as u8
	}

	pub fn dither(
		width: u32,
		height: u32,
		pixels: &[u32],
		palette: &[ril::Rgba],
		ditherable: &dyn Ditherable,
		saliencies: Option<&[f32]>,
		weight: f32,
		frame_index: u32,
		dither: bool,
		enforced_dither: bool,
	) -> Box<[u16]> {
		let mut q_pixels = vec![0u16; pixels.len()];
		let mut curve = GilbertCurve::new(
			width,
			height,
			pixels,
			palette,
			&mut q_pixels,
			ditherable,
			saliencies,
			weight,
			frame_index,
			dither,
			enforced_dither,
		);
		curve.run();
		Box::from(q_pixels)
	}

	pub fn dithering(
		width: u32,
		height: u32,
		pixels: &[u32],
		palette: &[ril::Rgba],
		ditherable: &dyn Ditherable,
		saliencies: Option<&[f32]>,
		weight: f32,
		frame_index: u32,
		dither: bool,
		enforced_dither: bool,
	) -> Box<[u16]> {
		Self::dither(
			width,
			height,
			pixels,
			palette,
			ditherable,
			saliencies,
			weight,
			frame_index,
			dither,
			enforced_dither,
		)
	}

	fn new(
		width: u32,
		height: u32,
		pixels: &'a [u32],
		palette: &'a [ril::Rgba],
		q_pixels: &'a mut [u16],
		ditherable: &'a dyn Ditherable,
		saliencies: Option<&'a [f32]>,
		weight: f32,
		frame_index: u32,
		dither: bool,
		enforced_dither: bool,
	) -> Self {
		let n_max_color = palette.len();
		let m_has_alpha = weight < 0.0;
		let abs_weight = weight.abs().max(1e-6);
		let base_spread = (255.0 / (n_max_color as f32).cbrt()) * 0.8;
		let sorted_by_y_diff = saliencies.is_some() && n_max_color >= 128 && abs_weight >= 0.02 && (!m_has_alpha || abs_weight < 0.18);

		let margin = if abs_weight < 0.0025 { 12 } else if abs_weight < 0.004 { 8 } else { 6 };

		let mut beta = if n_max_color > 4 { 0.6 - 0.00625 * n_max_color as f32 } else { 1.0 };
		if n_max_color > 4 {
			let boundary = 0.005 - 0.0000625 * n_max_color as f32;
			beta = if abs_weight > boundary {
				0.25f32.max(beta - n_max_color as f32 * abs_weight)
			} else {
				1.5f32.min(beta + n_max_color as f32 * abs_weight)
			};
			if n_max_color > 16 && n_max_color <= 32 && abs_weight < 0.003 {
				beta += 0.075;
			} else if abs_weight < 0.0015 || (n_max_color > 32 && n_max_color < 256) {
				beta += 0.1;
			}
			if n_max_color >= 64 && ((abs_weight > 0.012 && abs_weight < 0.0125) || (abs_weight > 0.025 && abs_weight < 0.03)) {
				beta += 0.05;
			} else if n_max_color > 32 && n_max_color < 64 && abs_weight < 0.015 {
				beta = 0.55;
			} else if n_max_color > 16 && n_max_color <= 32 && abs_weight < 0.025 && abs_weight >= 0.005 {
				beta += 0.05 + abs_weight * n_max_color as f32;
			}
		} else {
			beta *= 0.95;
		}

		if n_max_color > 64 || (n_max_color > 4 && abs_weight > 0.02) {
			beta *= 0.4;
		}
		if n_max_color > 64 && abs_weight < 0.02 {
			beta = 0.18;
		}

		let mut dither_max_const: u8 = if abs_weight < 0.015 {
			if abs_weight > 0.0025 { 25 } else { 16 }
		} else {
			9
		};
		if abs_weight > 0.99 {
			beta = abs_weight;
			dither_max_const = 25;
		}

		let edge = if m_has_alpha { 1.0 } else { abs_weight.exp() - 0.25 };
		let raw_dither_max = if saliencies.is_some() && (m_has_alpha || (sorted_by_y_diff && abs_weight < 0.03)) {
			dither_max_const as f32 / abs_weight
		} else if m_has_alpha {
			dither_max_const as f32 / abs_weight.sqrt()
		} else {
			let deviation = if abs_weight > 0.0025 { -0.25 } else { 1.0 };
			if dither_max_const > 9 {
				BitmapUtilities::sqr((dither_max_const as f32).sqrt() + edge * deviation)
			} else {
				dither_max_const as f32 * if saliencies.is_some() { 2.0 } else { std::f32::consts::E }
			}
		};

		let density = if n_max_color > 16 { 3200.0 } else { 1500.0 };
		let raw_dither_max = if n_max_color as f32 / abs_weight > 5000.0 && (abs_weight > 0.045 || (abs_weight > 0.01 && n_max_color < 64)) {
			BitmapUtilities::sqr(5.0 + edge)
		} else if abs_weight < 0.03 && (n_max_color as f32 / abs_weight) < density && n_max_color >= 16 && n_max_color < 256 {
			BitmapUtilities::sqr(5.0 + edge)
		} else {
			raw_dither_max
		};
		let dither_max = Self::to_u8_clamped(raw_dither_max);

		Self {
			width,
			height,
			pixels,
			palette,
			q_pixels,
			ditherable,
			saliencies,
			weight: abs_weight,
			frame_index,
			dither,
			m_enforced_dither: enforced_dither,
			m_has_alpha,
			sorted_by_y_diff,
			base_spread,
			beta,
			dither_max,
			dither_max_const,
			weights: vec![],
			error_deque: VecDeque::new(),
			margin,
			n_max_color,
		}
	}

	fn normal_distribution(x: f32, peak: f32) -> f32 {
		const MEAN: f32 = 0.5;
		const STD_DEV: f32 = 0.1;
		let exponent = -((x - MEAN).powi(2)) / (2.0 * STD_DEV.powi(2));
		let pdf = 1.0 / (STD_DEV * (2.0 * std::f32::consts::PI).sqrt()) * exponent.exp();
		let max_pdf = 1.0 / (STD_DEV * (2.0 * std::f32::consts::PI).sqrt());
		0.0f32.max(peak.min((pdf / max_pdf) * peak))
	}

	fn dither_pixel(&self, x: u32, y: u32, mut c2: ril::Rgba, beta: f32) -> u16 {
		let bidx = (x + y * self.width) as usize;
		let argb = self.pixels[bidx];
		let pixel = ril::Rgba::new(
			((argb >> 16) & 0xFF) as u8,
			((argb >> 8) & 0xFF) as u8,
			(argb & 0xFF) as u8,
			((argb >> 24) & 0xFF) as u8,
		);

		let r_pix = c2.r;
		let g_pix = c2.g;
		let b_pix = c2.b;
		let a_pix = c2.a;

		let q_pixel_index = self.q_pixels[bidx] as usize;
		let strength = 1.0 / 3.0;
		let accepted_diff = 2.0_f32.max(self.n_max_color as f32 - self.margin as f32);
		let saliency = self.saliencies.map_or(1.0, |s| s[bidx]);

		if self.n_max_color <= 4 && saliency > 0.2 && saliency < 0.25 {
			c2 = BlueNoise::diffuse(pixel, self.palette[q_pixel_index], beta * 2.0 / saliency, strength, x, y);
		} else if self.n_max_color <= 4 || CielabConvertor::y_diff(&pixel, &c2) < (2.0 * accepted_diff) as f64 {
			if self.n_max_color > 64 {
				let kappa = if saliency < 0.6 { beta * 0.15 / saliency } else { beta * 0.4 / saliency };
				c2 = BlueNoise::diffuse(pixel, self.palette[q_pixel_index], kappa, strength, x, y);
			} else if self.m_enforced_dither && self.n_max_color > 16 && self.weight < 0.005 {
				c2 = BlueNoise::diffuse(pixel, self.palette[q_pixel_index], beta * Self::normal_distribution(saliency, 0.5) + beta, strength, x, y);
			} else if self.m_enforced_dither {
				c2 = BlueNoise::diffuse(pixel, self.palette[q_pixel_index], beta * 0.5 / saliency, strength, x, y);
			}
		}

		let gamma = if self.n_max_color <= 32 && self.weight < 0.01 && self.weight > 0.007 { 1.0 - beta } else { beta };
		if self.n_max_color > 4 && CielabConvertor::y_diff(&pixel, &c2) > (gamma * accepted_diff) as f64 {
			if self.margin > 6 || gamma > beta {
				let mut kappa = if saliency < 0.4 { beta * 0.4 * saliency } else { beta * 0.4 / saliency };
				let mut c1 = ril::Rgba::new(r_pix, g_pix, b_pix, a_pix);
				if self.n_max_color > 32 && saliency < 0.9 {
					kappa = beta * Self::normal_distribution(saliency, 2.0);
				} else {
					if self.weight >= 0.0015 && saliency < 0.6 {
						c1 = pixel;
					}
					if self.weight < 0.005 && saliency < 0.6 {
						kappa = beta * Self::normal_distribution(saliency, if self.weight < 0.0008 { 2.5 } else { 1.75 });
					} else if self.n_max_color >= 32 || CielabConvertor::y_diff(&c1, &c2) > (gamma as f64 * std::f64::consts::PI * accepted_diff as f64) {
						let ub = 1.0 - self.n_max_color as f32 / 320.0;
						if saliency > 0.15 && saliency < ub {
							kappa = beta * (if !self.sorted_by_y_diff && self.weight < 0.0025 { 0.55 } else { 0.5 }) / saliency;
						} else {
							kappa = beta * Self::normal_distribution(saliency, if self.weight < 0.0025 { 1.82 } else { 2.0 });
						}
					}
				}
				c2 = BlueNoise::diffuse(c1, self.palette[q_pixel_index], kappa, strength, x, y);
			} else if self.n_max_color <= 32 && self.weight >= 0.004 {
				c2 = BlueNoise::diffuse(c2, self.palette[q_pixel_index], beta * Self::normal_distribution(saliency, 0.25), strength, x, y);
			} else {
				c2 = ril::Rgba::new(r_pix, g_pix, b_pix, a_pix);
			}
		}

		if (self.dither_max_const as usize) < 16 && self.n_max_color > 4 && saliency < 0.6 && CielabConvertor::y_diff(&pixel, &c2) > (self.margin - 1) as f64 {
			c2 = ril::Rgba::new(r_pix, g_pix, b_pix, a_pix);
		}
		if self.n_max_color > 32 && saliency > 0.95 {
			let kappa = beta * 0.05_f32.max(0.75 - self.n_max_color as f32 / 128.0) * saliency;
			c2 = BlueNoise::diffuse(pixel, self.palette[q_pixel_index], kappa, strength, x, y);
		}

		let c2_argb = ((c2.a as u32) << 24) | ((c2.r as u32) << 16) | ((c2.g as u32) << 8) | (c2.b as u32);
		self.ditherable.dither_color_index(self.palette, c2_argb, bidx as i32)
	}

	fn diffuse_pixel(&mut self, x: i32, y: i32) {
		let bidx = (x + y * self.width as i32) as usize;
		let argb = self.pixels[bidx];
		let pixel = ril::Rgba::new(
			((argb >> 16) & 0xFF) as u8,
			((argb >> 8) & 0xFF) as u8,
			(argb & 0xFF) as u8,
			((argb >> 24) & 0xFF) as u8,
		);
		let mut error = ErrorBox::from_color(&pixel);
		let mut i = if self.sorted_by_y_diff { self.weights.len() as isize - 1 } else { 0 };
		let mut max_err = (self.dither_max_const - 1) as f32;

		for eb in &self.error_deque {
			if i < 0 || i >= self.weights.len() as isize {
				break;
			}
			for j in 0..eb.len() {
				error[j] += eb[j] * self.weights[i as usize];
				if error[j] > max_err {
					max_err = error[j];
				}
			}
			i += if self.sorted_by_y_diff { -1 } else { 1 };
		}

		let r_pix = (error[0] as i32).clamp(0, 255) as u8;
		let g_pix = (error[1] as i32).clamp(0, 255) as u8;
		let b_pix = (error[2] as i32).clamp(0, 255) as u8;
		let a_pix = (error[3] as i32).clamp(0, 255) as u8;

		let mut c2 = ril::Rgba::new(r_pix, g_pix, b_pix, a_pix);
		let mut q_pixel_index: u16;
		let saliency = self.saliencies.map_or(1.0, |s| s[bidx]);

		if self.saliencies.is_some() && self.dither && !self.sorted_by_y_diff && (!self.m_has_alpha || pixel.a < a_pix) {
			if (self.n_max_color >= 256 && saliency > 0.99) || (self.m_has_alpha && ((pixel.a as f32 - a_pix as f32) < 0.5 * self.margin as f32)) {
				let c2_argb = ((c2.a as u32) << 24) | ((c2.r as u32) << 16) | ((c2.g as u32) << 8) | (c2.b as u32);
				q_pixel_index = self.ditherable.dither_color_index(self.palette, c2_argb, bidx as i32);
			} else {
				q_pixel_index = self.dither_pixel(x as u32, y as u32, c2, self.beta);
			}
		} else if self.n_max_color <= 32 && a_pix > 0xF0 {
			let c2_argb = ((c2.a as u32) << 24) | ((c2.r as u32) << 16) | ((c2.g as u32) << 8) | (c2.b as u32);
			q_pixel_index = self.ditherable.dither_color_index(self.palette, c2_argb, bidx as i32);

			let accepted_diff = 2.0_f64.max(self.n_max_color as f64 - self.margin as f64);
			if self.saliencies.is_some() && (CielabConvertor::y_diff(&pixel, &c2) > accepted_diff || CielabConvertor::u_diff(&pixel, &c2) > (2.0 * accepted_diff)) {
				if self.dither && !(self.m_has_alpha && self.n_max_color < 24) {
					c2 = BlueNoise::dither_pixel(
						pixel,
						self.saliencies.map_or(1.0, |s| s[bidx]),
						x as u32,
						y as u32,
						self.base_spread,
						self.frame_index
					);
				} else {
					let strength = 1.0 / 3.0;
					c2 = BlueNoise::diffuse(pixel, self.palette[q_pixel_index as usize], strength, strength, x as u32, y as u32);
				}
				let c2_argb = ((c2.a as u32) << 24) | ((c2.r as u32) << 16) | ((c2.g as u32) << 8) | (c2.b as u32);
				q_pixel_index = self.ditherable.dither_color_index(self.palette, c2_argb, bidx as i32);
			}
		} else {
			let c2_argb = ((c2.a as u32) << 24) | ((c2.r as u32) << 16) | ((c2.g as u32) << 8) | (c2.b as u32);
			q_pixel_index = self.ditherable.dither_color_index(self.palette, c2_argb, bidx as i32);
		}

		if self.error_deque.len() >= self.dither_max_const as usize {
			self.error_deque.pop_front();
		} else if !self.error_deque.is_empty() {
			self.init_weights(self.error_deque.len());
		}

		c2 = self.palette[q_pixel_index as usize];
		self.q_pixels[bidx] = q_pixel_index;

		error[0] = r_pix as f32 - c2.r as f32;
		error[1] = g_pix as f32 - c2.g as f32;
		error[2] = b_pix as f32 - c2.b as f32;
		error[3] = a_pix as f32 - c2.a as f32;

		let denoise = self.n_max_color > 2;
		error.y_diff = if self.sorted_by_y_diff { CielabConvertor::y_diff(&pixel, &c2) } else { 1.0 };

		let mut unaccepted = false;
		let err_length = if denoise { error.len() - 1 } else { 0 };
		for j in 0..err_length {
			if error[j].abs() >= self.dither_max as f32 {
				if self.sorted_by_y_diff && self.saliencies.is_none() {
					unaccepted = true;
				}

				if self.m_has_alpha && self.saliencies.is_none() {
					if error[j].abs() >= (self.dither_max as f32 * std::f32::consts::E * std::f32::consts::PI) || error[3] < 0.0 {
						error[j] = (error[j] / max_err * 20.0).tanh() * (self.dither_max as f32 - 1.0);
					}
					continue;
				}

				error[j] = (error[j] / max_err * 20.0).tanh() * (self.dither_max as f32 - 1.0);
			}

			if self.sorted_by_y_diff && self.saliencies.is_none() && error[j].abs() >= self.dither_max_const as f32 {
				unaccepted = true;
			}
		}

		if unaccepted {
			if self.saliencies.is_some() {
				q_pixel_index = self.dither_pixel(x as u32, y as u32, c2, self.beta);
			} else if CielabConvertor::y_diff(&pixel, &c2) > 3.0 && CielabConvertor::u_diff(&pixel, &c2) > 3.0 {
				if self.dither {
					c2 = BlueNoise::dither_pixel(
						pixel,
						self.saliencies.map_or(1.0, |s| s[bidx]),
						x as u32,
						y as u32,
						self.base_spread,
						self.frame_index
					);
				} else {
					let strength = 1.0 / 3.0;
					c2 = BlueNoise::diffuse(pixel, self.palette[q_pixel_index as usize], strength, strength, x as u32, y as u32);
				}
				let c2_argb = ((c2.a as u32) << 24) | ((c2.r as u32) << 16) | ((c2.g as u32) << 8) | (c2.b as u32);
				q_pixel_index = self.ditherable.dither_color_index(self.palette, c2_argb, bidx as i32);
			}

			self.q_pixels[bidx] = q_pixel_index;
		}

		if self.sorted_by_y_diff {
			insert_error_in_order(&mut self.error_deque, error);
		} else {
			self.error_deque.push_back(error);
		}
	}

	fn generate_2d(&mut self, x: i32, y: i32, ax: i32, ay: i32, bx: i32, by: i32) {
		let w = (ax + ay).abs();
		let h = (bx + by).abs();
		let dax = ax.signum();
		let day = ay.signum();
		let dbx = bx.signum();
		let dby = by.signum();

		if h == 1 {
			let mut cx = x;
			let mut cy = y;
			for _ in 0..w {
				self.diffuse_pixel(cx, cy);
				cx += dax;
				cy += day;
			}
			return;
		}

		if w == 1 {
			let mut cx = x;
			let mut cy = y;
			for _ in 0..h {
				self.diffuse_pixel(cx, cy);
				cx += dbx;
				cy += dby;
			}
			return;
		}

		let mut ax2 = ax / 2;
		let mut ay2 = ay / 2;
		let mut bx2 = bx / 2;
		let mut by2 = by / 2;

		let w2 = (ax2 + ay2).abs();
		let h2 = (bx2 + by2).abs();

		if 2 * w > 3 * h {
			if (w2 % 2) != 0 && w > 2 {
				ax2 += dax;
				ay2 += day;
			}
			self.generate_2d(x, y, ax2, ay2, bx, by);
			self.generate_2d(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by);
			return;
		}

		if (h2 % 2) != 0 && h > 2 {
			bx2 += dbx;
			by2 += dby;
		}

		self.generate_2d(x, y, bx2, by2, ax2, ay2);
		self.generate_2d(x + bx2, y + by2, ax, ay, bx - bx2, by - by2);
		self.generate_2d(
			x + (ax - dax) + (bx2 - dbx),
			y + (ay - day) + (by2 - dby),
			-bx2,
			-by2,
			-(ax - ax2),
			-(ay - ay2),
		);
	}

	fn init_weights(&mut self, size: usize) {
		if size <= 1 {
			return;
		}
		let weight_ratio = (Self::BLOCK_SIZE + 1.0).powf(1.0 / (size as f32 - 1.0));
		let mut w = 1.0f32;
		let mut sumweight = 0.0f32;
		self.weights = vec![0.0; size];
		for c in 0..size {
			sumweight += 1.0 / w;
			self.weights[size - c - 1] = 1.0 / w;
			w *= weight_ratio;
		}

		w = 0.0;
		for c in 0..size {
			self.weights[c] /= sumweight;
			w += self.weights[c];
		}
		if !self.weights.is_empty() {
			self.weights[0] += 1.0 - w;
		}
	}

	fn run(&mut self) {
		let cap = self.dither_max_const.max(2) as usize;
		self.error_deque.clear();
		self.error_deque.resize_with(cap, ErrorBox::new);
		self.init_weights(cap);

		if self.width >= self.height {
			self.generate_2d(0, 0, self.width as i32, 0, 0, self.height as i32);
		} else {
			self.generate_2d(0, 0, 0, self.height as i32, self.width as i32, 0);
		}
	}
}