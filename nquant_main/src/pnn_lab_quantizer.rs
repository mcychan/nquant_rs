/* Fast pairwise nearest neighbor based algorithm for multilevel thresholding
Copyright (C) 2004-2016 Mark Tyler and Dmitry Groshev
Copyright (c) 2018-2026 Miller Cy Chan
* error measure; time used is proportional to number of bins squared - WJ */

use crate::apng_writer;
use crate::bitmap_utilities;
use crate::bitmap_utilities::{BitmapUtilities, ProcessedImage};
use crate::blue_noise::BlueNoise;
use crate::cielab_convertor::CielabConvertor;
use crate::gilbert_curve::GilbertCurve;
use crate::pnn_quantizer::{ALPHA_THRESHOLD, COEFFICIENTS, TRANS_RATE};
use crate::trait_rs::{Ditherable, Quantizer};
use palette::Lab;
use std::collections::HashMap;
use std::fmt;
use std::sync::RwLock;

pub struct PnnLabQuantizer {
	pub(crate) saliencies: Option<Vec<f32>>,
	pub(crate) pixel_map: RwLock<HashMap<u32, Lab>>,
	pub(crate) nearest_map: RwLock<HashMap<usize, u16>>,
	pub(crate) closest_map: RwLock<HashMap<usize, Vec<u16>>>,
	pub(crate) m_palette: Option<Vec<ril::Rgba>>,
	pub(crate) m_transparent_pixel_index: i32,
	pub(crate) m_transparent_color: ril::Rgba,
	pub(crate) has_semi_transparency: bool,
	pub(crate) is_ga: bool,
	pub(crate) is_nano: bool,
	pub(crate) proportional: f32,
	pub(crate) ratio: f32,
	pub(crate) ratio_y: f32,
	pub(crate) weight: f32,
	pub(crate) pr: f32,
	pub(crate) pg: f32,
	pub(crate) pb: f32,
	pub(crate) pa: f32,
	pub(crate) dither: bool,
}

impl Clone for PnnLabQuantizer {
	fn clone(&self) -> Self {
		Self {
			saliencies: self.saliencies.clone(),
			pixel_map: RwLock::new(self.pixel_map.read().unwrap().clone()),
			nearest_map: RwLock::new(self.nearest_map.read().unwrap().clone()),
			closest_map: RwLock::new(self.closest_map.read().unwrap().clone()),
			m_palette: self.m_palette.clone(),
			m_transparent_pixel_index: self.m_transparent_pixel_index,
			m_transparent_color: self.m_transparent_color,
			has_semi_transparency: self.has_semi_transparency,
			is_ga: self.is_ga,
			is_nano: self.is_nano,
			proportional: self.proportional,
			ratio: self.ratio,
			ratio_y: self.ratio_y,
			weight: self.weight,
			pr: self.pr,
			pg: self.pg,
			pb: self.pb,
			pa: self.pa,
			dither: self.dither,
		}
	}
}

impl Default for PnnLabQuantizer {
	fn default() -> Self {
		Self::new()
	}
}

impl fmt::Display for PnnLabQuantizer {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(
			f,
			"An adaptation of fast pairwise nearest neighbor based algorithm with CIELAB color space"
		)
	}
}

impl PnnLabQuantizer {
	pub fn new() -> Self {
		Self {
			saliencies: None,
			pixel_map: RwLock::new(HashMap::new()),
			nearest_map: RwLock::new(HashMap::new()),
			closest_map: RwLock::new(HashMap::new()),
			m_palette: None,
			m_transparent_pixel_index: -1,
			m_transparent_color: ril::Rgba::transparent(),
			has_semi_transparency: false,
			is_ga: false,
			is_nano: false,
			proportional: 1.0,
			ratio: 0.5,
			ratio_y: 0.5,
			weight: 1.0,
			pr: COEFFICIENTS[0][0],
			pg: COEFFICIENTS[0][1],
			pb: COEFFICIENTS[0][2],
			pa: 0.3333,
			dither: true,
		}
	}

	pub fn from_quantizer(quantizer: &PnnLabQuantizer) -> Self {
		Self {
			saliencies: quantizer.saliencies.clone(),
			pixel_map: RwLock::new(quantizer.pixel_map.read().unwrap().clone()),
			nearest_map: RwLock::new(HashMap::new()),
			closest_map: RwLock::new(HashMap::new()),
			m_palette: quantizer.m_palette.clone(),
			m_transparent_pixel_index: quantizer.m_transparent_pixel_index,
			m_transparent_color: quantizer.m_transparent_color,
			has_semi_transparency: quantizer.has_semi_transparency,
			is_ga: true,
			is_nano: quantizer.is_nano,
			proportional: quantizer.proportional,
			ratio: quantizer.ratio,
			ratio_y: quantizer.ratio_y,
			weight: quantizer.weight,
			pr: quantizer.pr,
			pg: quantizer.pg,
			pb: quantizer.pb,
			pa: quantizer.pa,
			dither: quantizer.dither,
		}
	}

	pub fn has_alpha(&self) -> bool {
		self.m_transparent_pixel_index >= 0
	}

	pub fn is_ga(&self) -> bool {
		self.is_ga
	}

	pub fn get_proportional(&self) -> f32 {
		self.proportional
	}

	pub fn set_ratio(&mut self, ratio_x: f32, ratio_y: f32) {
		self.ratio = ratio_x.min(1.0);
		self.ratio_y = ratio_y.min(1.0);
	}

	pub fn clear(&mut self) {
		if let Some(ref mut sals) = self.saliencies {
			sals.clear();
		}

		self.closest_map.write().unwrap().clear();
		self.nearest_map.write().unwrap().clear();
		self.pixel_map.write().unwrap().clear();
	}

	fn argb_from_rgba(c: &ril::Rgba) -> u32 {
		((c.a as u32) << 24) | ((c.r as u32) << 16) | ((c.g as u32) << 8) | (c.b as u32)
	}

	fn rgba_from_argb(argb: u32) -> ril::Rgba {
		let a = ((argb >> 24) & 0xFF) as u8;
		let r = ((argb >> 16) & 0xFF) as u8;
		let g = ((argb >> 8) & 0xFF) as u8;
		let b = (argb & 0xFF) as u8;
		ril::Rgba::new(r, g, b, a)
	}

	pub(crate) fn grab_pixels(&mut self, source: &ril::Image<ril::Rgba>) -> Option<Vec<u32>> {
		let (w, h) = source.dimensions();
		let mut pixels = vec![0u32; (w * h) as usize];
		let mut semi_trans_count = 0;
		let mut transparent_color = ril::Rgba::transparent();
		let mut transparent_pixel_index = -1;

		BitmapUtilities::grab_pixels(
			source,
			&mut pixels,
			&mut semi_trans_count,
			&mut transparent_color,
			&mut transparent_pixel_index,
			ALPHA_THRESHOLD
		);

		self.has_semi_transparency = semi_trans_count > 0;
		self.m_transparent_color = transparent_color;
		self.m_transparent_pixel_index = transparent_pixel_index;
		Some(pixels)
	}

	pub(crate) fn get_lab(&self, argb: u32) -> Lab {
		if let Some(lab) = self.pixel_map.read().unwrap().get(&argb) {
			*lab
		} else {
			let c = Self::rgba_from_argb(argb);
			let lab = CielabConvertor::rgb_to_lab(&c);
			self.pixel_map.write().unwrap().insert(argb, lab);
			lab
		}
	}

	fn find_nn(&self, bins: &mut [Option<PnnBin>], idx: usize, texicab: bool) {
		let mut nn = 0i32;
		let mut err = f32::MAX;

		let (n1, alpha1, lc, ac, bc) = {
			let bin1 = bins[idx].as_ref().unwrap();
			(bin1.cnt, bin1.alpha, bin1.lc, bin1.ac, bin1.bc)
		};
		let lab1 = Lab::new(lc, ac, bc);

		let mut i = bins[idx].as_ref().unwrap().fw as usize;
		while i != 0 {
			let (n2, alpha2, l2, a2, b2, fw2) = {
				let bin_i = bins[i].as_ref().unwrap();
				(bin_i.cnt, bin_i.alpha, bin_i.lc, bin_i.ac, bin_i.bc, bin_i.fw)
			};

			let nerr2 = (n1 * n2) / (n1 + n2);
			if nerr2 >= err {
				i = fw2 as usize;
				continue;
			}

			let lab2 = Lab::new(l2, a2, b2);
			let alpha_diff = if self.has_semi_transparency {
				BitmapUtilities::sqr(alpha2 - alpha1) * TRANS_RATE
			} else {
				0.0
			};
			let mut nerr = nerr2 * alpha_diff;
			if nerr >= err {
				i = fw2 as usize;
				continue;
			}

			if self.has_semi_transparency || !texicab {
				nerr += (1.0 - self.ratio) * nerr2 * BitmapUtilities::sqr(lab2.l - lab1.l) as f32;
				if nerr >= err {
					i = fw2 as usize;
					continue;
				}
				nerr += (1.0 - self.ratio) * nerr2 * BitmapUtilities::sqr(lab2.a - lab1.a) as f32;
				if nerr >= err {
					i = fw2 as usize;
					continue;
				}
				nerr += (1.0 - self.ratio) * nerr2 * BitmapUtilities::sqr(lab2.b - lab1.b) as f32;
			} else {
				nerr += (1.0 - self.ratio) * nerr2 * (lab2.l - lab1.l).abs();
				if nerr >= err {
					i = fw2 as usize;
					continue;
				}
				nerr += (1.0 - self.ratio) * nerr2
					* (BitmapUtilities::sqr(lab2.a - lab1.a) + BitmapUtilities::sqr(lab2.b - lab1.b)).sqrt();
			}

			if nerr >= err {
				i = fw2 as usize;
				continue;
			}

			let delta_l = CielabConvertor::l_prime_div_k_l_s_l(lab1, lab2);
			nerr += self.ratio * nerr2 * BitmapUtilities::sqr(delta_l) as f32;
			if nerr >= err {
				i = fw2 as usize;
				continue;
			}

			let mut a1_prime = 0.0f64;
			let mut a2_prime = 0.0f64;
			let mut c_prime_1 = 0.0f64;
			let mut c_prime_2 = 0.0f64;
			let delta_c = CielabConvertor::c_prime_div_k_l_s_l(
				lab1,
				lab2,
				&mut a1_prime,
				&mut a2_prime,
				&mut c_prime_1,
				&mut c_prime_2,
			);
			nerr += self.ratio * nerr2 * BitmapUtilities::sqr(delta_c) as f32;
			if nerr >= err {
				i = fw2 as usize;
				continue;
			}

			let mut bar_c_prime = 0.0f64;
			let mut bar_h_prime = 0.0f64;
			let delta_h = CielabConvertor::h_prime_div_k_l_s_l(
				lab1,
				lab2,
				a1_prime,
				a2_prime,
				c_prime_1,
				c_prime_2,
				&mut bar_c_prime,
				&mut bar_h_prime,
			);
			nerr += self.ratio * nerr2 * BitmapUtilities::sqr(delta_h) as f32;
			if nerr >= err {
				i = fw2 as usize;
				continue;
			}

			nerr += self.ratio * nerr2 * CielabConvertor::r_t(bar_c_prime, bar_h_prime, delta_c, delta_h) as f32;
			if nerr >= err {
				i = fw2 as usize;
				continue;
			}

			err = nerr;
			nn = i as i32;
			i = fw2 as usize;
		}

		let bin1 = bins[idx].as_mut().unwrap();
		bin1.err = err;
		bin1.nn = nn;
	}

	pub(crate) fn get_bins(
		&mut self,
		pixels: &[u32],
		palette: &mut [ril::Rgba],
		n_max_colors: &mut u32,
	) -> (Vec<Option<PnnBin>>, u16) {
		let mut quan_rt = 1i16;
		let mut maxbins: usize = 0;

		let mut bins: Vec<Option<PnnBin>> = (0..=65535).map(|_| None).collect();
		if *n_max_colors < 128 {
			self.saliencies = Some(vec![0.0; pixels.len()]);
		} else {
			self.saliencies = None;
		}
		let saliency_base = 0.1f32;

		for (i, &pixel) in pixels.iter().enumerate() {
			let mut c = Self::rgba_from_argb(pixel);
			if c.a <= ALPHA_THRESHOLD {
				c = self.m_transparent_color;
			}

			let argb_c = Self::argb_from_rgba(&c);
			let index = BitmapUtilities::get_argb_index(argb_c, self.has_semi_transparency, self.has_alpha()) as usize;

			let lab1 = self.get_lab(argb_c);
			let tb = bins[index].get_or_insert(PnnBin {
				alpha: 0.0,
				lc: 0.0,
				ac: 0.0,
				bc: 0.0,
				cnt: 0.0,
				err: 0.0,
				nn: 0,
				fw: 0,
				bk: 0,
				tm: 0,
				mtm: 0,
			});
			tb.alpha += c.a as f32;
			tb.lc += lab1.l;
			tb.ac += lab1.a;
			tb.bc += lab1.b;
			tb.cnt += 1.0;

			if let Some(ref mut sals) = self.saliencies {
				if i < sals.len() {
					sals[i] = saliency_base + (1.0 - saliency_base) * (lab1.l / 100.0) * (c.a as f32 / 255.0);
				}
			}
		}

		for i in 0..bins.len() {
			if let Some(mut b_node) = bins[i].take() {
				if b_node.cnt <= 0.0 {
					continue;
				}
				let d = 1.0 / b_node.cnt;
				b_node.alpha *= d;
				b_node.lc *= d;
				b_node.ac *= d;
				b_node.bc *= d;
				bins[maxbins as usize] = Some(b_node);
				maxbins += 1;
			}
		}

		self.proportional = BitmapUtilities::sqr(*n_max_colors as f32) / maxbins as f32;
		if (self.has_alpha() || self.has_semi_transparency) && *n_max_colors < 32 {
			quan_rt = -1;
		}

		self.weight = ((*n_max_colors as f32) * 1.0 / maxbins as f32).min(0.9);
		self.is_nano = self.weight <= 0.015;

		if (*n_max_colors < 16 && self.weight < 0.0075)
			|| self.weight < 0.001
			|| (self.weight > 0.0015 && self.weight < 0.0022)
		{
			quan_rt = 2;
		}

		if self.weight < (if self.is_ga { 0.03 } else { 0.04 }) && self.pg < 1.0 && self.pg >= COEFFICIENTS[0][1] {
			if *n_max_colors >= 64 {
				quan_rt = 0;
			}
		}
		if *n_max_colors > 16 && *n_max_colors < 64 {
			let weight_b = *n_max_colors as f32 / 8000.0;
			if (weight_b - self.weight).abs() < 0.001 {
				quan_rt = 2;
			}
		}

		let unique_colors_count = self.pixel_map.read().unwrap().len();
		if unique_colors_count <= *n_max_colors as usize {
			*n_max_colors = unique_colors_count as u32;
			let mut k = 0usize;
			let pixel_map = self.pixel_map.read().unwrap();
			for &pixel in pixel_map.keys() {
				if k < palette.len() {
					let prev_a = palette[k].a;
					palette[k] = Self::rgba_from_argb(pixel);
					if k > 1 && prev_a == 0 {
						palette.swap(k, 0);
					}
					k += 1;
				}
			}
			self.m_palette = Some(palette[..*n_max_colors as usize].to_vec());
			return (Vec::new(), maxbins as u16);
		}

		let quan_fn = |cnt: f32| -> f32 {
			if quan_rt > 0 {
				if quan_rt > 1 {
					(cnt.powf(0.75) as i32) as f32
				} else if *n_max_colors < 64 {
					(cnt.sqrt() as i32) as f32
				} else {
					cnt.sqrt()
				}
			} else {
				cnt
			}
		};

		let mut j = 0usize;
		while j + 1 < maxbins as usize {
			let (left, right) = bins.split_at_mut(j + 1);
			if let (Some(curr), Some(next)) = (left[j].as_mut(), right[0].as_mut()) {
				curr.fw = (j + 1) as i32;
				next.bk = j as i32;
				curr.cnt = quan_fn(curr.cnt);
			}
			j += 1;
		}
		if let Some(curr) = bins[j].as_mut() {
			curr.cnt = quan_fn(curr.cnt);
		}

		let texicab = self.proportional > 0.0225 && !self.has_semi_transparency;

		if !self.is_ga {
			if self.has_semi_transparency {
				self.ratio = 0.5;
			} else if quan_rt != 0 && *n_max_colors < 64 {
				if self.proportional > 0.018 && self.proportional < 0.022 {
					self.ratio = (self.proportional + self.weight * (3.622f32).exp()).min(1.0);
				} else if self.proportional > 0.1 {
					self.ratio = (1.0 - self.weight).min(1.0);
				} else if self.proportional > 0.04 {
					self.ratio = (self.weight * (2.44f32).exp()).min(1.0);
				} else if self.proportional > 0.028 {
					self.ratio = (self.weight * (3.225f32).exp()).min(1.0);
				} else {
					let beta = if *n_max_colors < 16 && maxbins % 2 == 0 { 2 } else { 1 };
					self.ratio = (self.proportional + (beta as f32) * self.weight * (1.947f32).exp()).min(1.0);
				}
			} else if *n_max_colors > 256 {
				self.ratio = (1.0 - 1.0 / self.proportional).min(1.0);
			} else {
				self.ratio = (1.0 - self.weight * 0.7).max(0.98).min(1.0);
			}

			if !self.has_semi_transparency && quan_rt < 0 {
				self.ratio = (self.weight * (1.947f32).exp()).min(1.0);
			}
		}

		let mut heap = vec![0i32; bins.len() + 1];
		for i in 0..maxbins {
			self.find_nn(&mut bins[..], i as usize, texicab);
			let err = bins[i as usize].as_ref().unwrap().err;
			heap[0] += 1;
			let mut l = heap[0];
			while l > 1 {
				let l2 = l >> 1;
				let h = heap[l2 as usize] as usize;
				if bins[h].as_ref().unwrap().err <= err {
					break;
				}
				heap[l as usize] = h as i32;
				l = l2;
			}
			heap[l as usize] = i as i32;
		}

		if !self.is_ga
			&& quan_rt > 0
			&& *n_max_colors < 64
			&& (self.proportional < 0.023 || self.proportional > 0.05)
			&& self.proportional < 0.1
		{
			self.ratio = (self.proportional - self.weight * (2.107f32).exp()).min(1.0);
		} else if self.is_ga {
			self.ratio = self.ratio_y;
		}

		let extbins = maxbins as i32 - *n_max_colors as i32;
		let mut i = 0i32;
		while i < extbins {
			let mut tb_nn: usize;
			let mut b1: usize;
			loop {
				b1 = heap[1] as usize;
				let tb = bins[b1].as_ref().unwrap();
				let tb_tm = tb.tm;
				let tb_mtm = tb.mtm;
				tb_nn = tb.nn as usize;
				let nb_mtm = bins[tb_nn].as_ref().unwrap().mtm;

				if tb_tm >= tb_mtm && nb_mtm <= tb_tm {
					break;
				}
				if tb_mtm == u16::MAX as i32 {
					let last_idx = heap[0] as usize;
					b1 = heap[last_idx] as usize;
					heap[1] = b1 as i32;
					heap[0] -= 1;
				} else {
					self.find_nn(&mut bins, b1, texicab);
					bins[b1].as_mut().unwrap().tm = i;
				}

				let err = bins[b1].as_ref().unwrap().err;
				let mut l = 1usize;
				let heap_len = heap[0] as usize;
				while (l << 1) <= heap_len {
					let mut l2 = l << 1;
					if l2 < heap_len
						&& bins[heap[l2] as usize].as_ref().unwrap().err
						> bins[heap[l2 + 1] as usize].as_ref().unwrap().err
					{
						l2 += 1;
					}
					let h = heap[l2] as usize;
					if err <= bins[h].as_ref().unwrap().err {
						break;
					}
					heap[l] = h as i32;
					l = l2;
				}
				heap[l] = b1 as i32;
			}

			let (n1, n2, bk, fw, alpha1, lc1, ac1, bc1, alpha2, lc2, ac2, bc2) = {
				let tb = bins[b1].as_ref().unwrap();
				let nb = bins[tb_nn].as_ref().unwrap();
				(
					tb.cnt, nb.cnt, nb.bk, nb.fw, tb.alpha, tb.lc, tb.ac, tb.bc, nb.alpha, nb.lc, nb.ac, nb.bc,
				)
			};

			let d = 1.0 / (n1 + n2);
			i += 1;

			{
				let tb = bins[b1].as_mut().unwrap();
				tb.alpha = d * (n1 * alpha1 + n2 * alpha2);
				tb.lc = d * (n1 * lc1 + n2 * lc2);
				tb.ac = d * (n1 * ac1 + n2 * ac2);
				tb.bc = d * (n1 * bc1 + n2 * bc2);
				tb.cnt += n2;
				tb.mtm = i;
			}

			let nb_bk = bk as usize;
			let nb_fw = fw as usize;
			bins[nb_bk].as_mut().unwrap().fw = fw;
			bins[nb_fw].as_mut().unwrap().bk = bk;
			bins[tb_nn].as_mut().unwrap().mtm = u16::MAX as i32;
		}

		let mut k = 0usize;
		let mut idx = 0usize;
		while k < *n_max_colors as usize {
			if let Some(b_node) = bins[idx].as_ref() {
				let alpha = if self.has_semi_transparency || self.has_alpha() {
					b_node.alpha.round().clamp(0.0, 255.0) as u8
				} else {
					255
				};
				let lab = Lab::new(b_node.lc, b_node.ac, b_node.bc);
				let rgba = CielabConvertor::lab_to_rgb(lab, alpha);
				palette[k] = ril::Rgba::new(rgba.r, rgba.g, rgba.b, alpha);
				idx = b_node.fw as usize;
			} else {
				break;
			}
			k += 1;
		}
		self.m_palette = Some(palette[..*n_max_colors as usize].to_vec());
		(bins, maxbins as u16)
	}

	pub fn pnnquan(&mut self, pixels: &[u32], palette: &mut [ril::Rgba], n_max_colors: &mut u32) {
		let _ = self.get_bins(pixels, palette, n_max_colors);
	}

	fn nearest_color_index(&self, palette: &[ril::Rgba], n_max_colors: u32, argb: u32, _pos: i32) -> u16 {
		let mut c = Self::rgba_from_argb(argb);
		if c.a <= ALPHA_THRESHOLD {
			c = self.m_transparent_color;
		}

		let argb_c = Self::argb_from_rgba(&c);
		let offset = if !self.is_nano {
			argb_c as usize
		} else {
			BitmapUtilities::get_argb_index(argb_c, self.has_semi_transparency, self.has_alpha()) as usize
		};
		if let Some(&k) = self.nearest_map.read().unwrap().get(&offset) {
			return k;
		}

		let mut k: u32 = 0;
		if n_max_colors > 2 && self.has_alpha() && c.a > ALPHA_THRESHOLD {
			k = 1;
		}

		let mut mindist = f32::MAX;
		let lab1 = self.get_lab(argb_c);

		for i in k..n_max_colors {
			let c2 = palette[i as usize];
			let mut curdist = if self.has_semi_transparency {
				BitmapUtilities::sqr(c2.a as f32 - c.a as f32) * TRANS_RATE
			} else {
				0.0
			};
			if curdist > mindist {
				continue;
			}

			let lab2 = self.get_lab(Self::argb_from_rgba(&c2));

			if n_max_colors <= 4 {
				curdist += BitmapUtilities::sqr(c2.r as f32 - c.r as f32);
				if curdist > mindist {
					continue;
				}
				curdist += BitmapUtilities::sqr(c2.g as f32 - c.g as f32);
				if curdist > mindist {
					continue;
				}
				curdist += BitmapUtilities::sqr(c2.b as f32 - c.b as f32);
				if self.has_semi_transparency {
					if curdist > mindist {
						continue;
					}
					curdist += BitmapUtilities::sqr(c2.a as f32 - c.a as f32);
				}
			} else if self.has_semi_transparency || n_max_colors < 16 {
				curdist += BitmapUtilities::sqr(lab2.l - lab1.l);
				if curdist > mindist {
					continue;
				}
				curdist += BitmapUtilities::sqr(lab2.a - lab1.a);
				if curdist > mindist {
					continue;
				}
				curdist += BitmapUtilities::sqr(lab2.b - lab1.b);
			} else if n_max_colors > 32 {
				curdist += (lab2.l - lab1.l).abs();
				if curdist > mindist {
					continue;
				}
				curdist += (BitmapUtilities::sqr(lab2.a - lab1.a) + BitmapUtilities::sqr(lab2.b - lab1.b)).sqrt();
			} else {
				let delta_l = CielabConvertor::l_prime_div_k_l_s_l(lab1, lab2);
				curdist += BitmapUtilities::sqr(delta_l) as f32;
				if curdist > mindist {
					continue;
				}

				let mut a1_prime = 0.0f64;
				let mut a2_prime = 0.0f64;
				let mut c_prime_1 = 0.0f64;
				let mut c_prime_2 = 0.0f64;
				let delta_c = CielabConvertor::c_prime_div_k_l_s_l(
					lab1,
					lab2,
					&mut a1_prime,
					&mut a2_prime,
					&mut c_prime_1,
					&mut c_prime_2,
				);
				curdist += BitmapUtilities::sqr(delta_c) as f32;
				if curdist > mindist {
					continue;
				}

				let mut bar_c_prime = 0.0f64;
				let mut bar_h_prime = 0.0f64;
				let delta_h = CielabConvertor::h_prime_div_k_l_s_l(
					lab1,
					lab2,
					a1_prime,
					a2_prime,
					c_prime_1,
					c_prime_2,
					&mut bar_c_prime,
					&mut bar_h_prime,
				);
				curdist += BitmapUtilities::sqr(delta_h) as f32;
				if curdist > mindist {
					continue;
				}

				curdist += CielabConvertor::r_t(bar_c_prime, bar_h_prime, delta_c, delta_h) as f32;
			}

			if curdist > mindist {
				continue;
			}
			mindist = curdist;
			k = i;
		}
		self.nearest_map.write().unwrap().insert(offset, k as u16);
		k as u16
	}

	fn hybrid_color_index(&self, palette: &[ril::Rgba], n_max_colors: u32, argb: u32, _pos: i32) -> u16 {
		let c = Self::rgba_from_argb(argb);
		let offset = if !self.is_nano {
			argb as usize
		} else {
			BitmapUtilities::get_argb_index(argb, self.has_semi_transparency, self.has_alpha()) as usize
		};
		if let Some(&k) = self.nearest_map.read().unwrap().get(&offset) {
			return k;
		}

		let mut k: u32 = 0;
		let mut mindist = f32::MAX;
		let lab1 = self.get_lab(argb);

		for i in k..n_max_colors {
			let c2 = palette[i as usize];
			let lab2 = self.get_lab(Self::argb_from_rgba(&c2));

			let mut curdist = if self.has_semi_transparency {
				BitmapUtilities::sqr(c2.a as f32 - c.a as f32) * TRANS_RATE
			} else {
				0.0
			};

			if (lab2.l - lab1.l).abs() < n_max_colors as f32 {
				curdist += BitmapUtilities::sqr(lab2.l - lab1.l);
				if curdist > mindist {
					continue;
				}
				curdist += BitmapUtilities::sqr(lab2.a - lab1.a);
				if curdist > mindist {
					continue;
				}
				curdist += BitmapUtilities::sqr(lab2.b - lab1.b);
			} else {
				let delta_l = CielabConvertor::l_prime_div_k_l_s_l(lab1, lab2);
				curdist += BitmapUtilities::sqr(delta_l) as f32;
				if curdist > mindist {
					continue;
				}

				let mut a1_prime = 0.0f64;
				let mut a2_prime = 0.0f64;
				let mut c_prime_1 = 0.0f64;
				let mut c_prime_2 = 0.0f64;
				let delta_c = CielabConvertor::c_prime_div_k_l_s_l(
					lab1,
					lab2,
					&mut a1_prime,
					&mut a2_prime,
					&mut c_prime_1,
					&mut c_prime_2,
				);
				curdist += BitmapUtilities::sqr(delta_c) as f32;
				if curdist > mindist {
					continue;
				}

				let mut bar_c_prime = 0.0f64;
				let mut bar_h_prime = 0.0f64;
				let delta_h = CielabConvertor::h_prime_div_k_l_s_l(
					lab1,
					lab2,
					a1_prime,
					a2_prime,
					c_prime_1,
					c_prime_2,
					&mut bar_c_prime,
					&mut bar_h_prime,
				);
				curdist += BitmapUtilities::sqr(delta_h) as f32;
				if curdist > mindist {
					continue;
				}

				curdist += CielabConvertor::r_t(bar_c_prime, bar_h_prime, delta_c, delta_h) as f32;
			}

			if curdist > mindist {
				continue;
			}
			mindist = curdist;
			k = i;
		}
		self.nearest_map.write().unwrap().insert(offset, k as u16);
		k as u16
	}

	fn closest_color_index(&self, palette: &[ril::Rgba], n_max_colors: u32, argb: u32, pos: i32) -> u16 {
		let c = Self::rgba_from_argb(argb);
		if c.a <= ALPHA_THRESHOLD {
			return self.nearest_color_index(palette, n_max_colors, argb, pos);
		}

		let offset = if !self.is_nano {
			argb as usize
		} else {
			BitmapUtilities::get_argb_index(argb, self.has_semi_transparency, self.has_alpha()) as usize
		};

		let closest = if let Some(cl) = self.closest_map.read().unwrap().get(&offset) {
			cl.clone()
		} else {
			let mut cl = vec![0u16; 4];
			cl[2] = u16::MAX;
			cl[3] = u16::MAX;

			for k in 0..n_max_colors {
				let c2 = palette[k as usize];
				let mut err = self.pr * (1.0 - self.ratio) * BitmapUtilities::sqr(c2.r as f32 - c.r as f32);
				if err >= cl[3] as f32 {
					continue;
				}
				err += self.pg * (1.0 - self.ratio) * BitmapUtilities::sqr(c2.g as f32 - c.g as f32);
				if err >= cl[3] as f32 {
					continue;
				}
				err += self.pb * (1.0 - self.ratio) * BitmapUtilities::sqr(c2.b as f32 - c.b as f32);
				if err >= cl[3] as f32 {
					continue;
				}

				if self.has_semi_transparency {
					err += self.pa * BitmapUtilities::sqr(c2.a as f32 - c.a as f32);
				}

				for coeff in &COEFFICIENTS {
					err += self.ratio * BitmapUtilities::sqr(coeff[0] * (c2.r as f32 - c.r as f32));
					if err >= cl[3] as f32 {
						break;
					}
					err += self.ratio * BitmapUtilities::sqr(coeff[1] * (c2.g as f32 - c.g as f32));
					if err >= cl[3] as f32 {
						break;
					}
					err += self.ratio * BitmapUtilities::sqr(coeff[2] * (c2.b as f32 - c.b as f32));
					if err >= cl[3] as f32 {
						break;
					}
				}

				let err_u16 = err.clamp(0.0, u16::MAX as f32) as u16;
				if err_u16 < cl[2] {
					cl[1] = cl[0];
					cl[3] = cl[2];
					cl[0] = k as u16;
					cl[2] = err_u16;
				} else if err_u16 < cl[3] {
					cl[1] = k as u16;
					cl[3] = err_u16;
				}
			}

			if cl[3] == u16::MAX {
				cl[1] = cl[0];
			}
			self.closest_map.write().unwrap().insert(offset, cl.clone());
			cl
		};

		let denom = ((closest[3] as u32) + (closest[2] as u32)).max(1);
		let idx = if closest[2] == 0 || (rand::random::<u32>() % denom) <= closest[3] as u32 {
			0usize
		} else {
			1usize
		};

		let pixel_color = palette[closest[idx] as usize];
		let max_err = n_max_colors;
		if closest[idx + 2] as u32 >= max_err || closest[idx] == 0 || pixel_color.a < c.a {
			return self.nearest_color_index(palette, n_max_colors, argb, pos);
		}
		closest[idx]
	}

	pub fn quantize_image_by_pal(
		&mut self,
		pixels: &[u32],
		width: u32,
		height: u32,
		palette: &[ril::Rgba],
		frame_index: u32,
		dither: bool,
	) -> Vec<u8> {
		let q_pixels = self.dither(pixels, palette, width, height, frame_index, dither);

		self.closest_map.write().unwrap().clear();
		self.nearest_map.write().unwrap().clear();
		self.pixel_map.write().unwrap().clear();

		if palette.len() > 256 {
			let mut raw_rgba = Vec::with_capacity(q_pixels.len() * 4);
			for &idx in &q_pixels {
				let p = palette[idx as usize];
				raw_rgba.extend_from_slice(&[p.r, p.g, p.b, p.a]);
			}

			let mut frame_bytes = Vec::new();
			let _ = apng_writer::add_image(
				&mut frame_bytes,
				width,
				height,
				&raw_rgba,
				png::ColorType::Rgba,
				png::BitDepth::Eight,
			);
			frame_bytes
		} else {
			let dest = ril::Image::new(width, height, ril::Rgba::transparent());
			match BitmapUtilities::process_image_pixels(dest, palette, &q_pixels, self.has_alpha()) {
				bitmap_utilities::ProcessedImage::Bytes(b) => b,
				bitmap_utilities::ProcessedImage::Image(img) => {
					let mut raw_rgba = Vec::with_capacity((width * height * 4) as usize);
					for row in img.pixels() {
						for px in row {
							raw_rgba.extend_from_slice(&[px.r, px.g, px.b, px.a]);
						}
					}
					let mut frame_bytes = Vec::new();
					let _ = apng_writer::add_image(
						&mut frame_bytes,
						width,
						height,
						&raw_rgba,
						png::ColorType::Rgba,
						png::BitDepth::Eight,
					);
					frame_bytes
				}
			}
		}
	}

	fn quantize_image_rgba(
		&mut self,
		pixels: &[u32],
		width: u32,
		height: u32,
		n_max_colors: &mut u32,
		frame_index: u32,
		dither: bool,
	) -> Vec<u8> {
		if *n_max_colors <= 32 {
			self.pr = 1.0;
			self.pg = 1.0;
			self.pb = 1.0;
			self.pa = 1.0;
		} else {
			self.pr = COEFFICIENTS[0][0];
			self.pg = COEFFICIENTS[0][1];
			self.pb = COEFFICIENTS[0][2];
		}

		let palettes = if let Some(ref existing) = self.m_palette {
			existing.clone()
		} else {
			let mut pals = vec![ril::Rgba::black(); *n_max_colors as usize];
			if *n_max_colors > 2 {
				self.pnnquan(pixels, &mut pals, n_max_colors);
			} else if self.has_alpha() {
				pals[0] = self.m_transparent_color;
				pals[1] = ril::Rgba::black();
			} else {
				pals[0] = ril::Rgba::black();
				pals[1] = ril::Rgba::white();
			}

			if self.has_alpha() && !pixels.is_empty() {
				let trans_idx = self.m_transparent_pixel_index.clamp(0, pixels.len() as i32 - 1) as usize;
				let k = self.nearest_color_index(&pals, *n_max_colors, pixels[trans_idx], trans_idx as i32) as usize;
				if *n_max_colors > 2 {
					pals[k] = self.m_transparent_color;
				} else if pals[k] != self.m_transparent_color {
					pals.swap(0, 1);
				}
			}

			let trimmed = pals[..(*n_max_colors as usize).min(pals.len())].to_vec();
			self.m_palette = Some(trimmed.clone());
			trimmed
		};

		self.quantize_image_by_pal(pixels, width, height, &palettes, frame_index, dither)
	}

	pub(crate) fn quantize_frame_bytes(
		&mut self,
		pixels: &[u32],
		width: u32,
		height: u32,
		palette: &[ril::Rgba],
		n_max_colors: &mut u32,
		frame_index: u32,
		dither: bool,
	) -> Vec<u8> {
		if *n_max_colors > 256 {
			self.m_palette = Some(palette[..(*n_max_colors as usize).min(palette.len())].to_vec());
			self.quantize_image_rgba(pixels, width, height, n_max_colors, frame_index, dither)
		} else {
			self.quantize_image_by_pal(pixels, width, height, palette, frame_index, dither)
		}
	}

	fn dither(
		&mut self,
		pixels: &[u32],
		palettes: &[ril::Rgba],
		width: u32,
		height: u32,
		frame_index: u32,
		dither: bool,
	) -> Box<[u16]> {
		self.dither = dither;
		let mut working_weight = self.weight;
		if self.has_semi_transparency {
			working_weight *= -1.0;
		}

		if dither && self.saliencies.is_none() && (palettes.len() <= 256 || working_weight.abs() > 0.99) {
			let mut sals = vec![0.0; pixels.len()];
			let saliency_base = 0.1f32;
			for i in 0..pixels.len() {
				let c = Self::rgba_from_argb(pixels[i]);
				let lab = self.get_lab(pixels[i]);
				sals[i] = saliency_base + (1.0 - saliency_base) * (lab.l / 100.0) * (c.a as f32 / 255.0);
			}
			self.saliencies = Some(sals);
		}

		let mut full_dither = !self.has_alpha() && palettes.len() >= 128 && working_weight.abs() < 0.02;
		if self.is_ga && !self.has_alpha() && palettes.len() >= 128 {
			full_dither = true;
		}

		if dither && full_dither {
			let mut q_pixels = vec![0u16; pixels.len()];
			BlueNoise::dither_image(
				pixels,
				palettes,
				self,
				&mut q_pixels,
				width,
				height,
				self.saliencies.as_deref(),
				frame_index,
			);
			return q_pixels.into_boxed_slice();
		}

		let mut q_pixels = GilbertCurve::dither(
			width,
			height,
			pixels,
			palettes,
			self,
			self.saliencies.as_deref(),
			working_weight,
			frame_index,
			dither,
		);

		if !dither && palettes.len() > 32 {
			let pixel_map_len = self.pixel_map.read().unwrap().len().max(1);
			let delta = (palettes.len() as f64).powi(2) / pixel_map_len as f64;
			let blue_weight = if delta > 0.023 {
				1.0
			} else {
				(36.921 * delta + 0.906) as f32
			};
			BlueNoise::dither(width, height, pixels, palettes, self, &mut q_pixels, blue_weight);
		}

		q_pixels
	}
}

pub(crate) struct PnnBin {
	pub(crate) alpha: f32,
	pub(crate) lc: f32,
	pub(crate) ac: f32,
	pub(crate) bc: f32,
	pub(crate) cnt: f32,
	pub(crate) err: f32,
	pub(crate) nn: i32,
	pub(crate) fw: i32,
	pub(crate) bk: i32,
	pub(crate) tm: i32,
	pub(crate) mtm: i32,
}

impl Quantizer for PnnLabQuantizer {
	fn quantize_image(
		&mut self,
		source: &ril::Image<ril::Rgba>,
		n_max_colors: &mut u32,
		frame_index: u32,
		dither: bool,
	) -> bitmap_utilities::ProcessedImage {
		let (width, height) = source.dimensions();
		let dest = ril::Image::new(width, height, ril::Rgba::transparent());

		let pixels = match self.grab_pixels(source) {
			Some(p) => p,
			None => return ProcessedImage::Image(dest),
		};

		if *n_max_colors <= 32 {
			self.pr = 1.0;
			self.pg = 1.0;
			self.pb = 1.0;
			self.pa = 1.0;
		} else {
			self.pr = COEFFICIENTS[0][0];
			self.pg = COEFFICIENTS[0][1];
			self.pb = COEFFICIENTS[0][2];
		}

		let palettes = if let Some(ref existing) = self.m_palette {
			existing.clone()
		} else {
			let mut pals = vec![ril::Rgba::black(); *n_max_colors as usize];
			if *n_max_colors > 2 {
				self.pnnquan(&pixels, &mut pals, n_max_colors);
			} else if self.has_alpha() {
				pals[0] = self.m_transparent_color;
				pals[1] = ril::Rgba::black();
			} else {
				pals[0] = ril::Rgba::black();
				pals[1] = ril::Rgba::white();
			}

			if self.has_alpha() && !pixels.is_empty() {
				let trans_idx = self.m_transparent_pixel_index.clamp(0, pixels.len() as i32 - 1) as usize;
				let k = self.nearest_color_index(&pals, *n_max_colors, pixels[trans_idx], trans_idx as i32) as usize;
				if *n_max_colors > 2 {
					pals[k] = self.m_transparent_color;
				} else if pals[k] != self.m_transparent_color {
					pals.swap(0, 1);
				}
			}

			let trimmed = pals[..(*n_max_colors as usize).min(pals.len())].to_vec();
			self.m_palette = Some(trimmed.clone());
			trimmed
		};

		let q_pixels = self.dither(&pixels, &palettes, width, height, frame_index, dither);

		self.closest_map.write().unwrap().clear();
		self.nearest_map.write().unwrap().clear();
		self.pixel_map.write().unwrap().clear();

		if *n_max_colors > 256 {
			let mut q_pixels_rgba = vec![ril::Rgba::black(); q_pixels.len()];
			for (i, &idx) in q_pixels.iter().enumerate() {
				if let Some(&c) = palettes.get(idx as usize) {
					q_pixels_rgba[i] = c;
				}
			}
			ProcessedImage::Image(BitmapUtilities::process_image_pixels_truecolor(
				dest,
				&q_pixels_rgba,
				self.has_semi_transparency,
			))
		} else {
			BitmapUtilities::process_image_pixels(dest, &palettes, &q_pixels, self.has_alpha())
		}
	}
}

impl Ditherable for PnnLabQuantizer {
	fn get_color_index(&self, argb: u32) -> u32 {
		BitmapUtilities::get_argb_index(argb, self.has_semi_transparency, self.has_alpha())
	}

	fn dither_color_index(&self, palette: &[ril::Rgba], argb: u32, index: i32) -> u16 {
		let n_max_colors = palette.len() as u32;
		if n_max_colors <= 4 {
			self.nearest_color_index(palette, n_max_colors, argb, index)
		} else if self.weight < 0.0005 && n_max_colors < 16 {
			self.hybrid_color_index(palette, n_max_colors, argb, index)
		} else {
			self.closest_color_index(palette, n_max_colors, argb, index)
		}
	}
}