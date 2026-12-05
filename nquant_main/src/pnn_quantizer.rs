/* Fast pairwise nearest neighbor based algorithm for multilevel thresholding
Copyright (C) 2004-2016 Mark Tyler and Dmitry Groshev
Copyright (c) 2018-2026 Miller Cy Chan
* error measure; time used is proportional to number of bins squared - WJ */

use crate::bitmap_utilities::BitmapUtilities;
use crate::blue_noise::BlueNoise;
use crate::gilbert_curve::GilbertCurve;
use crate::trait_rs::{Ditherable, Quantizer};
use ril::prelude::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use crate::bitmap_utilities;
use crate::bitmap_utilities::ProcessedImage::Image;

#[derive(Clone)]
pub struct PnnQuantizer {
	pub(crate) dither: bool,
	pub(crate) has_semi_transparency: bool,
	pub(crate) m_transparent_pixel_index: i32,
	pub(crate) m_transparent_color: ril::Rgba,
	pub(crate) m_palette: Option<Vec<ril::Rgba>>,
	pub(crate) nearest_map: RefCell<HashMap<usize, u16>>,
	pub(crate) closest_map: RefCell<HashMap<usize, Vec<u16>>>,
	pub(crate) pr: f32,
	pub(crate) pg: f32,
	pub(crate) pb: f32,
	pub(crate) pa: f32,
	pub(crate) ratio: f32,
	pub(crate) weight: f32,
}

impl fmt::Display for PnnQuantizer {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "An adaptation of fast pairwise nearest neighbor based algorithm")
	}
}

pub(crate) const ALPHA_THRESHOLD: u8 = 0x0F;
pub(crate) const COEFFICIENTS: [[f32; 3]; 3] = [
	[0.299, 0.587, 0.114],
	[-0.14713, -0.28886, 0.436],
	[0.615, -0.51499, -0.10001],
];
pub(crate) const TRANS_RATE: f32 = 1.0 - (512.0 + 101.0) / 768.0;

struct Pnnbin {
	ac: f32,
	rc: f32,
	gc: f32,
	bc: f32,
	cnt: f32,
	nn: i32,
	fw: i32,
	bk: i32,
	tm: i32,
	mtm: i32,
	err: f32,
}

impl PnnQuantizer {
	const COEFFICIENTS: [[f32; 3]; 3] = [
		[0.299f32, 0.587f32, 0.114f32],
		[-0.14713f32, -0.28886f32, 0.436f32],
		[0.615f32, -0.51499f32, -0.10001f32],
	];

	pub fn new() -> Self {
		Self {
			dither: true,
			has_semi_transparency: false,
			m_transparent_pixel_index: -1,
			m_transparent_color: ril::Rgba::transparent(),
			m_palette: None,
			nearest_map: RefCell::new(HashMap::new()),
			closest_map: RefCell::new(HashMap::new()),
			pr: 0.299,
			pg: 0.587,
			pb: 0.114,
			pa: 0.3333,
			ratio: 0.5,
			weight: 1.0,
		}
	}

	pub fn has_alpha(&self) -> bool {
		self.m_transparent_pixel_index >= 0
	}

	fn find_nn(&self, bins: &mut [Option<Pnnbin>], idx: usize) {
		let mut nn = 0;
		let mut err = f32::MAX;

		let (n1, wa, wr, wg, wb) = {
			let bin1 = bins[idx].as_ref().unwrap();
			(bin1.cnt, bin1.ac, bin1.rc, bin1.gc, bin1.bc)
		};

		let mut start = 0;
		if BlueNoise::TELL_BLUE_NOISE[idx & 4095] > 0 {
			start = if self.pg < Self::COEFFICIENTS[0][1] { Self::COEFFICIENTS.len() } else { 1 };
		}

		let mut i = bins[idx].as_ref().unwrap().fw as usize;
		while i != 0 {
			let (n2, a2, r2, g2, b2, fw2) = {
				let bin_i = bins[i].as_ref().unwrap();
				(bin_i.cnt, bin_i.ac, bin_i.rc, bin_i.gc, bin_i.bc, bin_i.fw)
			};

			let nerr2 = (n1 * n2) / (n1 + n2);
			if nerr2 >= err {
				i = fw2 as usize;
				continue;
			}

			let mut nerr = 0.0f32;
			if self.has_semi_transparency {
				nerr += nerr2 * self.pa * BitmapUtilities::sqr(a2 - wa);
				if nerr >= err {
					i = fw2 as usize;
					continue;
				}
			}

			nerr += nerr2 * (1.0 - self.ratio) * self.pr * BitmapUtilities::sqr(r2 - wr);
			if nerr >= err {
				i = fw2 as usize;
				continue;
			}

			nerr += nerr2 * (1.0 - self.ratio) * self.pg * BitmapUtilities::sqr(g2 - wg);
			if nerr >= err {
				i = fw2 as usize;
				continue;
			}

			nerr += nerr2 * (1.0 - self.ratio) * self.pb * BitmapUtilities::sqr(b2 - wb);
			if nerr >= err {
				i = fw2 as usize;
				continue;
			}

			let mut broken = false;
			for j in start..Self::COEFFICIENTS.len() {
				nerr += nerr2 * self.ratio * Self::COEFFICIENTS[j][0] * BitmapUtilities::sqr(r2 - wr);
				if nerr >= err {
					broken = true;
					break;
				}

				nerr += nerr2 * self.ratio * Self::COEFFICIENTS[j][1] * BitmapUtilities::sqr(g2 - wg);
				if nerr >= err {
					broken = true;
					break;
				}

				nerr += nerr2 * self.ratio * Self::COEFFICIENTS[j][2] * BitmapUtilities::sqr(b2 - wb);
				if nerr >= err {
					broken = true;
					break;
				}
			}

			if !broken {
				err = nerr;
				nn = i as i32;
			}

			i = fw2 as usize;
		}

		let bin1 = bins[idx].as_mut().unwrap();
		bin1.err = err as f32;
		bin1.nn = nn;
	}

	fn pnnquan(&mut self, pixels: &[u32], palettes: &mut Vec<ril::Rgba>, n_max_colors: u32) {
		let mut quan_rt: i16 = 1;
		let mut bins: Vec<Option<Pnnbin>> = (0..=65535).map(|_| None).collect();

		for &pixel in pixels {
			let a = ((pixel >> 24) & 0xFF) as u8;
			let r = ((pixel >> 16) & 0xFF) as u8;
			let g = ((pixel >> 8) & 0xFF) as u8;
			let b = (pixel & 0xFF) as u8;
			let mut c = ril::Rgba::new(r, g, b, a);
			if c.alpha() <= ALPHA_THRESHOLD {
				c = self.m_transparent_color;
			}

			let index = BitmapUtilities::get_argb_index(
				((c.alpha() as u32) << 24) | ((c.r as u32) << 16) | ((c.g as u32) << 8) | (c.b as u32),
				self.has_semi_transparency,
				n_max_colors < 64 || self.has_alpha(),
			) as usize;

			if bins[index].is_none() {
				bins[index] = Some(Pnnbin {
					ac: 0.0, rc: 0.0, gc: 0.0, bc: 0.0, cnt: 0.0,
					nn: 0, fw: 0, bk: 0, tm: 0, mtm: 0, err: 0.0,
				});
			}
			if let Some(b_node) = bins[index].as_mut() {
				b_node.ac += c.a as f32;
				b_node.rc += c.r as f32;
				b_node.gc += c.g as f32;
				b_node.bc += c.b as f32;
				b_node.cnt += 1.0;
			}
		}

		/* Cluster nonempty bins at one end of array */
		let mut maxbins = 0;
		for i in 0..bins.len() {
			if let Some(mut b_node) = bins[i].take() {
				let d = 1.0 / b_node.cnt;
				b_node.ac *= d;
				b_node.rc *= d;
				b_node.gc *= d;
				b_node.bc *= d;
				bins[maxbins] = Some(b_node);
				maxbins += 1;
			}
		}

		if n_max_colors < 16 {
			quan_rt = -1;
		}

		self.weight = (n_max_colors as f32 / maxbins as f32).min(0.9);
		if self.weight < 0.04 && self.pg < 1.0 && self.pg >= Self::COEFFICIENTS[0][1] {
			self.pr = 1.0;
			self.pg = 1.0;
			self.pb = 1.0;
			self.pa = 1.0;
			if n_max_colors >= 64 {
				quan_rt = 0;
			}
		}

		let quan_fn = |cnt: f32| -> f32 {
			if quan_rt > 0 {
				if n_max_colors < 64 { (cnt.sqrt() as i32) as f32 } else { cnt.sqrt() }
			} else if quan_rt < 0 {
				cnt.cbrt()
			} else {
				cnt
			}
		};

		let mut j = 0;
		while j + 1 < maxbins {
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
		
		/* Initialize nearest neighbors and build heap of them */
		let mut heap = vec![0; bins.len() + 1];
		for i in 0..maxbins {
			self.find_nn(&mut bins, i);
			let err = bins[i].as_ref().unwrap().err as f64;
			heap[0] += 1;
			let mut l = heap[0];
			while l > 1 {
				let l2 = l >> 1;
				let h = heap[l2 as usize] as usize;
				if (bins[h].as_ref().unwrap().err as f64) <= err {
					break;
				}
				heap[l as usize] = h as i32;
				l = l2;
			}
			heap[l as usize] = i as i32;
		}

		/* Merge bins which increase error the least */
		let extbins = maxbins as i32 - n_max_colors as i32;
		let mut i = 0;
		while i < extbins {
			let mut tb_nn;
			let mut b1;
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
					self.find_nn(&mut bins, b1);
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

			/* Do a merge */
			let (n1, n2, bk, fw, ac1, rc1, gc1, bc1, ac2, rc2, gc2, bc2) = {
				let tb = bins[b1].as_ref().unwrap();
				let nb = bins[tb_nn].as_ref().unwrap();
				(tb.cnt, nb.cnt, nb.bk, nb.fw, tb.ac, tb.rc, tb.gc, tb.bc, nb.ac, nb.rc, nb.gc, nb.bc)
			};

			let d = 1.0 / (n1 + n2);
			i += 1;

			{
				let tb = bins[b1].as_mut().unwrap();
				tb.ac = d * (n1 * ac1 + n2 * ac2).round();
				tb.rc = d * (n1 * rc1 + n2 * rc2).round();
				tb.gc = d * (n1 * gc1 + n2 * gc2).round();
				tb.bc = d * (n1 * bc1 + n2 * bc2).round();
				tb.cnt += n2;
				tb.mtm = i;
			}

			let nb_bk = bk as usize;
			let nb_fw = fw as usize;
			bins[nb_bk].as_mut().unwrap().fw = fw;
			bins[nb_fw].as_mut().unwrap().bk = bk;
			bins[tb_nn].as_mut().unwrap().mtm = 65535;
		}

		palettes.resize(n_max_colors as usize, ril::Rgba::black());
		let mut k = 0;
		let mut idx = 0;
		while k < n_max_colors && idx < maxbins {
			if let Some(b_node) = bins[idx].as_ref() {
				let alpha = if self.has_semi_transparency || self.has_alpha() {
					b_node.ac.round().clamp(0.0, 255.0) as u8
				} else {
					255
				};
				palettes[k as usize] = ril::Rgba::new(
					b_node.rc.clamp(0.0, 255.0) as u8,
					b_node.gc.clamp(0.0, 255.0) as u8,
					b_node.bc.clamp(0.0, 255.0) as u8,
					alpha,
				);
				idx = b_node.fw as usize;
			}
			k += 1;
		}
	}

	fn nearest_color_index(&self, palette: &[ril::Rgba], pixel: u32, _pos: i32) -> u16 {
		let n_max_colors = palette.len();
		let offset = if self.weight > 0.015 { pixel as usize } else { self.get_color_index(pixel) as usize };
		if let Some(&k) = self.nearest_map.borrow().get(&offset) {
			return k;
		}

		let a = ((pixel >> 24) & 0xFF) as u8;
		let r = ((pixel >> 16) & 0xFF) as u8;
		let g = ((pixel >> 8) & 0xFF) as u8;
		let b = (pixel & 0xFF) as u8;
		let mut c = ril::Rgba::new(r, g, b, a);
		if c.alpha() <= ALPHA_THRESHOLD {
			c = self.m_transparent_color;
		}

		let mut k = 0usize;
		if palette.len() > 2 && self.has_alpha() && c.alpha() > ALPHA_THRESHOLD {
			k = 1;
		}

		let mut pr = self.pr;
		let mut pg = self.pg;
		let mut pb = self.pb;
		let mut pa = self.pa;
		if palette.len() < 3 {
			pr = 1.0;
			pg = 1.0;
			pb = 1.0;
			pa = 1.0;
		}

		let mut mindist = f32::MAX;
		for i in k..n_max_colors {
			let c2 = palette[i];
			let mut curdist = pa * BitmapUtilities::sqr(c2.a as f32 - c.a as f32);
			if curdist > mindist {
				continue;
			}
			curdist += pr * BitmapUtilities::sqr(c2.r as f32 - c.r as f32);
			if curdist > mindist {
				continue;
			}
			curdist += pg * BitmapUtilities::sqr(c2.g as f32 - c.g as f32);
			if curdist > mindist {
				continue;
			}
			curdist += pb * BitmapUtilities::sqr(c2.b as f32 - c.b as f32);
			if curdist > mindist {
				continue;
			}

			mindist = curdist;
			k = i;
		}
		let res = k as u16;
		self.nearest_map.borrow_mut().insert(offset, res);
		res
	}

	fn closest_color_index(&self, palette: &[ril::Rgba], pixel: u32, pos: i32) -> u16 {
		let a = ((pixel >> 24) & 0xFF) as u8;
		let r = ((pixel >> 16) & 0xFF) as u8;
		let g = ((pixel >> 8) & 0xFF) as u8;
		let b = (pixel & 0xFF) as u8;
		let c = ril::Rgba::new(r, g, b, a);
		if c.alpha() <= ALPHA_THRESHOLD {
			return self.nearest_color_index(palette, pixel, pos);
		}

		let n_max_colors = palette.len();
		let offset = if self.weight > 0.015 { pixel as usize } else { self.get_color_index(pixel) as usize };

		let closest = if let Some(entry) = self.closest_map.borrow().get(&offset) {
			entry.clone()
		} else {
			let mut closest = vec![0u16; 4];
			closest[2] = u16::MAX;
			closest[3] = u16::MAX;

			let mut pr = self.pr;
			let mut pg = self.pg;
			let mut pb = self.pb;
			let mut pa = self.pa;
			if palette.len() < 3 {
				pr = 1.0;
				pg = 1.0;
				pb = 1.0;
				pa = 1.0;
			}

			let mut k = 0usize;
			while k < n_max_colors {
				let c2 = palette[k];
				let mut err = pr * BitmapUtilities::sqr(c.r as f32 - c2.r as f32);
				if err >= closest[3] as f32 {
					break;
				}
				err += pg * BitmapUtilities::sqr(c.g as f32 - c2.g as f32);
				if err >= closest[3] as f32 {
					break;
				}
				err += pb * BitmapUtilities::sqr(c.b as f32 - c2.b as f32);
				if err >= closest[3] as f32 {
					break;
				}
				if self.has_semi_transparency {
					err += pa * BitmapUtilities::sqr(c.a as f32 - c2.a as f32);
				}

				let err_u16 = err.clamp(0.0, u16::MAX as f32) as u16;
				if err_u16 < closest[2] {
					closest[1] = closest[0];
					closest[3] = closest[2];
					closest[0] = k as u16;
					closest[2] = err_u16;
				} else if err_u16 < closest[3] {
					closest[1] = k as u16;
					closest[3] = err_u16;
				}
				k += 1;
			}

			if closest[3] == u16::MAX {
				closest[1] = closest[0];
			}

			self.closest_map.borrow_mut().insert(offset, closest.clone());
			closest
		};

		let max_err = (palette.len() << 2) as u16;
		let mut idx = ((pos + 1) % 2) as usize;
		if (closest[3] as f32) * 0.67 < (closest[3] as f32 - closest[2] as f32) {
			idx = 0;
		} else if closest[0] > closest[1] {
			idx = (pos % 2) as usize;
		}

		if closest[idx + 2] >= max_err || (self.has_alpha() && closest[idx] == 0) {
			return self.nearest_color_index(palette, pixel, pos);
		}
		closest[idx]
	}

	fn dither(&mut self, pixels: &[u32], palettes: &[ril::Rgba], width: u32, height: u32, frame_index: u32, dither: bool) -> Box<[u16]> {
		self.dither = dither;
		let mut working_weight = self.weight;
		if self.has_semi_transparency {
			working_weight *= -1.0;
		}
		let mut q_pixels = GilbertCurve::dither(width, height, pixels, palettes, self, None, working_weight, frame_index, dither, true);

		if !dither && palettes.len() > 32 {
			BlueNoise::dither(width, height, pixels, palettes, self, &mut q_pixels, (working_weight).abs());
		}

		q_pixels
	}

	fn grab_pixels(&mut self, source: &ril::Image<ril::Rgba>) -> Option<Vec<u32>> {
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
}

impl Quantizer for PnnQuantizer {
	fn quantize_image(
		&mut self,
		source: &ril::Image<ril::Rgba>,
		n_max_colors: &mut u32,
		frame_index: u32,
		dither: bool,
	) -> bitmap_utilities::ProcessedImage {
		if *n_max_colors <= 32 {
			self.pr = 1.0;
			self.pg = 1.0;
			self.pb = 1.0;
			self.pa = 1.0;
		} else {
			self.pr = Self::COEFFICIENTS[0][0];
			self.pg = Self::COEFFICIENTS[0][1];
			self.pb = Self::COEFFICIENTS[0][2];
		}

		let (width, height) = source.dimensions();

		let dest = ril::Image::new(width, height, ril::Rgba::transparent());

		let pixels = match self.grab_pixels(source) {
			Some(p) => p,
			None => return Image(dest),
		};

		let mut palettes = vec![ril::Rgba::black(); *n_max_colors as usize];
		if *n_max_colors > 2 {
			self.pnnquan(&pixels, &mut palettes, *n_max_colors);
		} else {
			if self.has_alpha() {
				palettes[0] = self.m_transparent_color;
				palettes[1] = ril::Rgba::black();
			} else {
				palettes[0] = ril::Rgba::black();
				palettes[1] = ril::Rgba::white();
			}
		}
		self.m_palette = Some(palettes.clone());

		if self.m_transparent_pixel_index >= 0 {
			let k = self.nearest_color_index(
				&palettes,
				pixels[self.m_transparent_pixel_index as usize],
				self.m_transparent_pixel_index,
			);
			if *n_max_colors > 2 {
				palettes[0] = self.m_transparent_color;
			} else if palettes[k as usize] != self.m_transparent_color {
				palettes.swap(0, 1);
			}
		}

		let q_pixels = self.dither(&pixels, &palettes, width, height, frame_index, dither);

		self.closest_map.borrow_mut().clear();
		self.nearest_map.borrow_mut().clear();

		if *n_max_colors > 256 {
			let mut q_pixels_rgba = vec![ril::Rgba::black(); q_pixels.len()];
			for i in 0..q_pixels.len() {
				q_pixels_rgba[i] = palettes[q_pixels[i] as usize];
			}
			Image(BitmapUtilities::process_image_pixels_truecolor(
				dest,
				&q_pixels_rgba,
				self.has_semi_transparency,
			))
		} else {
			BitmapUtilities::process_image_pixels(dest, &palettes, &q_pixels, self.has_alpha())
		}
	}
}

impl Ditherable for PnnQuantizer {
	fn get_color_index(&self, argb: u32) -> u32 {
		BitmapUtilities::get_argb_index(argb, self.has_semi_transparency, self.has_alpha())
	}

	fn dither_color_index(&self, palette: &[ril::Rgba], argb: u32, index: i32) -> u16 {
		if self.dither {
			self.nearest_color_index(palette, argb, index)
		} else {
			self.closest_color_index(palette, argb, index)
		}
	}
}