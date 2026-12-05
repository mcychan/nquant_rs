use crate::bitmap_utilities::BitmapUtilities;
use crate::cielab_convertor::CielabConvertor;
use crate::trait_rs::Ditherable;
use palette::Lab;
use std::collections::HashMap;
use std::cell::RefCell;
use std::fmt;
use crate::bitmap_utilities;
use crate::bitmap_utilities::ProcessedImage::Image;
use crate::gilbert_curve::GilbertCurve;

pub struct Otsu {
	pub alpha_threshold: u8,
	pub has_semi_transparency: bool,
	pub m_transparent_pixel_index: i32,
	pub m_transparent_color: ril::Rgba,
	pub saliencies: Option<Vec<f32>>,
	pub pixel_map: RefCell<HashMap<u32, Lab>>,
	pub nearest_map: RefCell<HashMap<u32, u16>>,
}

impl fmt::Display for Otsu {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "An adaptation of Otsu's Image Segmentation Method")
	}
}

impl Otsu {
	pub fn new() -> Self {
		Self {
			alpha_threshold: 0xF,
			has_semi_transparency: false,
			m_transparent_pixel_index: -1,
			m_transparent_color: ril::Rgba::transparent(),
			saliencies: None,
			pixel_map: RefCell::new(HashMap::new()),
			nearest_map: RefCell::new(HashMap::new()),
		}
	}

	fn px(init: usize, end: usize, hist: &[i32]) -> f32 {
		let mut sum = 0;
		for i in init..=end {
			sum += hist[i];
		}
		sum as f32
	}

	fn mx(init: usize, end: usize, hist: &[i32]) -> f32 {
		let mut sum = 0;
		for i in init..=end {
			sum += (i as i32) * hist[i];
		}
		sum as f32
	}

	fn find_max(vec: &[f32], n: usize) -> u16 {
		let mut max_vec = 0.0f32;
		let mut idx = 0u16;

		for i in 1..(n - 1) {
			if vec[i] > max_vec {
				max_vec = vec[i];
				idx = i as u16;
			}
		}
		idx
	}

	fn get_histogram(&self, pixels: &[u32], hist: &mut [i32]) {
		for &pixel in pixels {
			let a = ((pixel >> 24) & 0xFF) as u8;
			let r = ((pixel >> 16) & 0xFF) as u8;
			let g = ((pixel >> 8) & 0xFF) as u8;
			let b = (pixel & 0xFF) as u8;
			let c = ril::Rgba::new(r, g, b, a);
			if c.a <= self.alpha_threshold {
				continue;
			}
			hist[c.r as usize] += 1;
			hist[c.g as usize] += 1;
			hist[c.b as usize] += 1;
		}
	}

	fn get_otsu_threshold(&self, pixels: &[u32]) -> u16 {
		let mut vet = vec![0.0f32; 256];
		let mut hist = vec![0i32; 256];

		self.get_histogram(pixels, &mut hist);

		for k in 1..255 {
			let p1 = Self::px(0, k, &hist);
			let p2 = Self::px(k + 1, 255, &hist);
			let mut p12 = p1 * p2;
			if p12 == 0.0 {
				p12 = 1.0;
			}
			let diff = (Self::mx(0, k, &hist) * p2) - (Self::mx(k + 1, 255, &hist) * p1);
			vet[k] = diff * diff / p12;
		}

		Self::find_max(&vet, 256)
	}

	fn threshold(&self, pixels: &[u32], dest: &mut [u32], thresh: u16, mut weight: f32) {
		let mut max_thresh = thresh as u8;
		let mut t = thresh;
		if t >= 200 {
			weight = 0.78;
			max_thresh = (t as f32 * weight) as u8;
			t = 200;
		}

		let min_thresh = (t as f32 * if self.m_transparent_pixel_index >= 0 { 0.9 } else { weight }) as u8;
		let shadow = if self.m_transparent_pixel_index >= 0 { 3.5 } else { 3.0 };

		for i in 0..pixels.len() {
			let pixel = pixels[i];
			let a = ((pixel >> 24) & 0xFF) as u8;
			let r = ((pixel >> 16) & 0xFF) as u8;
			let g = ((pixel >> 8) & 0xFF) as u8;
			let b = (pixel & 0xFF) as u8;
			let c = ril::Rgba::new(r, g, b, a);

			if c.a < self.alpha_threshold && (c.r as i32 + c.g as i32 + c.b as i32) > (max_thresh as i32) * 3 {
				dest[i] = ((c.a as u32) << 24) | (0xFF << 16) | (0xFF << 8) | 0xFF;
			} else if (c.r as i32 + c.g as i32 + c.b as i32) < (min_thresh as f64 * shadow) as i32 {
				dest[i] = (c.a as u32) << 24;
			}
		}
	}

	fn canny_filter(&self, width: usize, pixels_gray: &[u32], lower_threshold: f64, higher_threshold: f64, _dither: bool) -> Vec<u32> {
		let height = pixels_gray.len() / width;
		let area = width * height;

		let mut pixels_canny = vec![0u32; area];
		let gx: [[i32; 3]; 3] = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]];
		let gy: [[i32; 3]; 3] = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]];
		let mut g = vec![0.0; area];
		let mut theta = vec![0; area];
		let mut largest_g = 0.0;

		for i in 1..(height - 1) {
			for j in 1..(width - 1) {
				let mut gx_val = 0.0;
				let mut gy_val = 0.0;
				for x in -1..=1 {
					for y in -1..=1 {
						let px_val = pixels_gray[((i as isize + x) * width as isize + j as isize + y) as usize];
						let g_channel = ((px_val >> 8) & 0xFF) as f64;
						gx_val += (gx[(1 + x) as usize][(1 + y) as usize] as f64) * g_channel;
						gy_val += (gy[(1 + x) as usize][(1 + y) as usize] as f64) * g_channel;
					}
				}

				let center = i * width + j;
				g[center] = (gx_val.powi(2) + gy_val.powi(2)).sqrt();
				let atan_result = gy_val.atan2(gx_val) * 180.0 / std::f64::consts::PI;
				theta[center] = (180.0 + atan_result) as i32;

				if g[center] > largest_g {
					largest_g = g[center];
				}

				theta[center] = ((theta[center] as f64 / 45.0).round() * 45.0) as i32;
			}
		}

		let mut suppressed_g = vec![0.0; area];
		for i in 1..(height - 1) {
			for j in 1..(width - 1) {
				let center = i * width + j;
				let current_g = g[center];
				let th = theta[center];

				if th == 0 || th == 180 || th == 360 {
					if current_g >= g[center - 1] && current_g >= g[center + 1] {
						suppressed_g[center] = current_g;
					}
				} else if th == 45 || th == 225 {
					if current_g >= g[center + width + 1] && current_g >= g[center - width - 1] {
						suppressed_g[center] = current_g;
					}
				} else if th == 90 || th == 270 {
					if current_g >= g[center + width] && current_g >= g[center - width] {
						suppressed_g[center] = current_g;
					}
				} else {
					if current_g >= g[center + width - 1] && current_g >= g[center - width + 1] {
						suppressed_g[center] = current_g;
					}
				}
			}
		}

		let mut edges = vec![0; area];
		for i in 1..(height - 1) {
			for j in 1..(width - 1) {
				let center = i * width + j;
				let saliency = self.saliencies.as_ref().map_or(1.0, |s| s[center]);
				let mut factor = 1.0 - (saliency as f64 * 0.6);
				if factor < 0.15 {
					factor = 0.15;
				}

				let local_min = lower_threshold * largest_g * factor;
				let local_max = higher_threshold * largest_g * factor;

				if suppressed_g[center] >= local_max {
					edges[center] = 255;
				} else if suppressed_g[center] >= local_min {
					let mut connected = false;
					'outer: for x in -1..=1 {
						for y in -1..=1 {
							if suppressed_g[(center as isize + x * width as isize + y) as usize] >= local_max {
								connected = true;
								break 'outer;
							}
						}
					}
					if connected {
						edges[center] = 255;
					}
				}
			}
		}

		for i in 0..area {
			let pixel = pixels_gray[i];
			let a = ((pixel >> 24) & 0xFF) as u8;
			if edges[i] == 255 {
				pixels_canny[i] = (a as u32) << 24;
			} else {
				pixels_canny[i] = ((a as u32) << 24) | (0xFF << 16) | (0xFF << 8) | 0xFF;
			}
		}

		pixels_canny
	}

	pub fn get_lab(&self, argb: u32) -> Lab {
		let mut map = self.pixel_map.borrow_mut();
		if let Some(&lab) = map.get(&argb) {
			lab
		} else {
			let a = ((argb >> 24) & 0xFF) as u8;
			let r = ((argb >> 16) & 0xFF) as u8;
			let g = ((argb >> 8) & 0xFF) as u8;
			let b = (argb & 0xFF) as u8;
			let c = ril::Rgba::new(r, g, b, a);
			let lab = CielabConvertor::rgb_to_lab(&c);
			map.insert(argb, lab);
			lab
		}
	}

	fn convert_to_gray_scale(&mut self, pixels: &[u32], dest: &mut [u32]) {
		let mut min1 = 255.0f32;
		let mut max1 = 0.0f32;

		for &pixel in pixels {
			let alfa = ((pixel >> 24) & 0xFF) as u8;
			if alfa <= self.alpha_threshold {
				continue;
			}
			let green = ((pixel >> 8) & 0xFF) as f32;
			if min1 > green {
				min1 = green;
			}
			if max1 < green {
				max1 = green;
			}
		}

		let mut sals = vec![0.0f32; pixels.len()];
		let saliency_base = 0.1f32;
		for i in 0..pixels.len() {
			let pixel = pixels[i];
			let lab = self.get_lab(pixel);
			sals[i] = saliency_base + (1.0 - saliency_base) * (lab.l / 100.0) * ((pixel >> 24 & 0xFF) as f32 / 255.0);

			let alfa = ((pixel >> 24) & 0xFF) as u8;
			if alfa <= self.alpha_threshold {
				continue;
			}
			let green = ((pixel >> 8) & 0xFF) as f32;
			let grey = (((green - min1) * (255.0 / (max1 - min1))) as u8).clamp(0, 255);
			dest[i] = ((alfa as u32) << 24) | ((grey as u32) << 16) | ((grey as u32) << 8) | (grey as u32);
		}
		self.saliencies = Some(sals);
	}

	pub fn convert_gray_scale_to_binary(&mut self, img: &ril::Image<ril::Rgba>, is_grayscale: bool, dither: bool) -> bitmap_utilities::ProcessedImage {
		let bitmap_width = img.width();
		let bitmap_height = img.height();

		let mut pixels = vec![0u32; (bitmap_width * bitmap_height) as usize];
		let mut semi_trans_count = 0;
		if !BitmapUtilities::grab_pixels(img, &mut pixels, &mut semi_trans_count, &mut self.m_transparent_color, &mut self.m_transparent_pixel_index, self.alpha_threshold) {
			return Image(img.clone());
		}
		self.has_semi_transparency = semi_trans_count > 0;

		let mut pixels_gray = pixels.clone();
		if !is_grayscale {
			self.convert_to_gray_scale(&pixels, &mut pixels_gray);
		}

		let otsu_threshold = self.get_otsu_threshold(&pixels_gray);
		let (lower_threshold, higher_threshold) = if !dither {
			(otsu_threshold as f64 / 3.0, otsu_threshold as f64)
		} else {
			(0.03, 0.1)
		};

		let mut pixels_filtered = self.canny_filter(bitmap_width as usize, &pixels_gray, lower_threshold, higher_threshold, dither);
		self.threshold(&pixels_gray, &mut pixels_filtered, otsu_threshold, 1.0);

		let mut palettes = if self.m_transparent_pixel_index >= 0 {
			vec![self.m_transparent_color, ril::Rgba::new(0, 0, 0, 255)]
		} else {
			vec![ril::Rgba::new(0, 0, 0, 255), ril::Rgba::new(255, 255, 255, 255)]
		};

		let q_pixels = GilbertCurve::dither(bitmap_width, bitmap_height, &pixels_filtered, &palettes, self, None, 1.0, 0, dither, true);

		if self.m_transparent_pixel_index >= 0 {
			if let Some(&k) = q_pixels.get(self.m_transparent_pixel_index as usize) {
				if palettes[k as usize] != self.m_transparent_color {
					palettes.swap(0, 1);
				}
			}
		}

		self.nearest_map.borrow_mut().clear();
		BitmapUtilities::process_image_pixels(img.clone(), &palettes, &q_pixels, self.m_transparent_pixel_index >= 0)
	}
}

impl Ditherable for Otsu {
	fn get_color_index(&self, argb: u32) -> u32 {
		BitmapUtilities::get_argb_index(argb, self.has_semi_transparency, self.m_transparent_pixel_index > -1)
	}

	fn dither_color_index(&self, palette: &[ril::Rgba], argb: u32, _index: i32) -> u16 {
		if let Some(&k) = self.nearest_map.borrow().get(&argb) {
			return k;
		}

		let a = ((argb >> 24) & 0xFF) as u8;
		let r = ((argb >> 16) & 0xFF) as u8;
		let g = ((argb >> 8) & 0xFF) as u8;
		let b = (argb & 0xFF) as u8;
		let c = ril::Rgba::new(r, g, b, a);

		if c.a <= self.alpha_threshold {
			return 0;
		}

		let mut mindist = f64::MAX;
		let mut best_k = 0u16;

		for (i, p_col) in palette.iter().enumerate() {
			let curdist = BitmapUtilities::sqr(p_col.a as f64 - c.a as f64)
				+ BitmapUtilities::sqr(p_col.r as f64 - c.r as f64)
				+ BitmapUtilities::sqr(p_col.g as f64 - c.g as f64)
				+ BitmapUtilities::sqr(p_col.b as f64 - c.b as f64);
			if curdist < mindist {
				mindist = curdist;
				best_k = i as u16;
			}
		}

		self.nearest_map.borrow_mut().insert(argb, best_k);
		best_k
	}
}