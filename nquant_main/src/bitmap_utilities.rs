use crate::apng_writer;
use crate::trait_rs::Ditherable;

pub struct BitmapUtilities;

pub enum ProcessedImage {
	Image(ril::Image<ril::Rgba>),
	Bytes(Vec<u8>),
}

impl BitmapUtilities {
	pub const PROPERTY_TAG_INDEX_TRANSPARENT: u16 = 0x5104;

	pub fn swap<T>(x: &mut T, y: &mut T) {
		std::mem::swap(x, y);
	}

	pub fn sqr<T>(value: T) -> T
	where
		T: std::ops::Mul<Output = T> + Copy,
	{
		value * value
	}

	pub fn get_argb_1555(argb: u32) -> u32 {
		let a = ((argb >> 24) & 0xFF) as u8;
		let r = ((argb >> 16) & 0xFF) as u8;
		let g = ((argb >> 8) & 0xFF) as u8;
		let b = (argb & 0xFF) as u8;
		((a & 0x80) as u32) << 8 | ((r & 0xF8) as u32) << 7 | ((g & 0xF8) as u32) << 2 | ((b >> 3) as u32)
	}
	pub fn get_argb_index(argb: u32, has_semi_transparency: bool, has_transparency: bool) -> u32 {
		let a = ((argb >> 24) & 0xFF) as u8;
		let r = ((argb >> 16) & 0xFF) as u8;
		let g = ((argb >> 8) & 0xFF) as u8;
		let b = (argb & 0xFF) as u8;

		if has_semi_transparency {
			return ((a & 0xF0) as u32) << 8 | ((r & 0xF0) as u32) << 4 | (g & 0xF0) as u32 | ((b >> 4) as u32);
		}
		if has_transparency {
			return Self::get_argb_1555(argb);
		}
		((r & 0xF8) as u32) << 8 | ((g & 0xFC) as u32) << 3 | ((b >> 3) as u32)
	}

	pub fn argb_from_rgba(c: &ril::Rgba) -> u32 {
		((c.a as u32) << 24) | ((c.r as u32) << 16) | ((c.g as u32) << 8) | (c.b as u32)
	}

	pub fn rgba_from_argb(argb: u32) -> ril::Rgba {
		let a = ((argb >> 24) & 0xFF) as u8;
		let r = ((argb >> 16) & 0xFF) as u8;
		let g = ((argb >> 8) & 0xFF) as u8;
		let b = (argb & 0xFF) as u8;
		ril::Rgba::new(r, g, b, a)
	}
	fn calc_dither_pixel(c: &ril::Rgba, clamp: &[u16], rowerr: &[u32], cursor: usize, no_bias: bool) -> [u32; 4] {
		let mut dither_pixel = [0u32; 4];
		let r = c.r as usize;
		let g = c.g as usize;
		let b = c.b as usize;
		let a = c.a as usize;

		if no_bias {
			dither_pixel[0] = clamp[(((rowerr[cursor] + 0x1008) >> 4) as usize) + r] as u32;
			dither_pixel[1] = clamp[(((rowerr[cursor + 1] + 0x1008) >> 4) as usize) + g] as u32;
			dither_pixel[2] = clamp[(((rowerr[cursor + 2] + 0x1008) >> 4) as usize) + b] as u32;
			dither_pixel[3] = clamp[(((rowerr[cursor + 3] + 0x1008) >> 4) as usize) + a] as u32;
		} else {
			dither_pixel[0] = clamp[(((rowerr[cursor] + 0x2010) >> 5) as usize) + r] as u32;
			dither_pixel[1] = clamp[(((rowerr[cursor + 1] + 0x1008) >> 4) as usize) + g] as u32;
			dither_pixel[2] = clamp[(((rowerr[cursor + 2] + 0x2010) >> 5) as usize) + b] as u32;
			dither_pixel[3] = a as u32;
		}
		dither_pixel
	}

	pub fn quantize_image(
		width: usize,
		height: usize,
		pixels: &[u32],
		palette: &[ril::Rgba],
		ditherable: &dyn Ditherable,
		has_semi_transparency: bool,
		dither: bool,
	) -> Box<[u32]> {
		let mut q_pixels = vec![0u32; width * height];
		let n_max_colors = palette.len();
		let mut pixel_index = 0;

		if dither {
			const DJ: usize = 4;
			const BLOCK_SIZE: usize = 256;
			const DITHER_MAX: i16 = 20;
			let err_len = (width + 2) * DJ;
			let mut clamp = vec![0; DJ * BLOCK_SIZE];
			let mut limtb = vec![0; 2 * BLOCK_SIZE];

			for i in 0..BLOCK_SIZE {
				let idx = i as usize;
				clamp[idx] = 0;
				clamp[idx + BLOCK_SIZE] = i as u16;
				clamp[idx + BLOCK_SIZE * 2] = u8::MAX as u16;
				clamp[idx + BLOCK_SIZE * 3] = u8::MAX as u16;

				limtb[idx] = -DITHER_MAX;
				limtb[idx + BLOCK_SIZE] = DITHER_MAX;
			}

			for i in -DITHER_MAX..=DITHER_MAX {
				let limtb_idx = (i + BLOCK_SIZE as i16) as usize;
				limtb[limtb_idx] = i;
				if n_max_colors > 16 && i % 4 == 3 {
					limtb[limtb_idx] = 0;
				}
			}

			let no_bias = has_semi_transparency || n_max_colors < 64;
			let mut dir = 1;
			let mut row0 = vec![0u32; err_len];
			let mut row1 = vec![0u32; err_len];
			let mut lookup = vec![0u32; 65536];

			for i in 0..height {
				if dir < 0 {
					pixel_index += width - 1;
				}

				let mut cursor0 = DJ;
				let mut cursor1 = width * DJ;
				row1[cursor1] = 0;
				row1[cursor1 + 1] = 0;
				row1[cursor1 + 2] = 0;
				row1[cursor1 + 3] = 0;

				for j in 0..width {
					let argb = pixels[pixel_index];
					let a = ((argb >> 24) & 0xFF) as u8;
					let r = ((argb >> 16) & 0xFF) as u8;
					let g = ((argb >> 8) & 0xFF) as u8;
					let b = (argb & 0xFF) as u8;
					let c = ril::Rgba::new(r, g, b, a);

					let dither_pixel = Self::calc_dither_pixel(&c, &clamp, &row0, cursor0, no_bias);
					let mut r_pix = dither_pixel[0];
					let mut g_pix = dither_pixel[1];
					let mut b_pix = dither_pixel[2];
					let mut a_pix = dither_pixel[3];

					let c1_argb = (a_pix << 24) | (r_pix << 16) | (g_pix << 8) | b_pix;

					if no_bias && a_pix > 0xF0 {
						let offset = ditherable.get_color_index(c1_argb) as usize;
						if lookup[offset] == 0 {
							lookup[offset] = if c.a == 0 {
								1
							} else {
								(ditherable.dither_color_index(palette, c1_argb, (i + j) as i32) + 1) as u32
							};
						}
						q_pixels[pixel_index] = lookup[offset] - 1;
					} else {
						q_pixels[pixel_index] = if c.a == 0 {
							0
						} else {
							ditherable.dither_color_index(palette, c1_argb, (i + j) as i32) as u32
						};
					}

					let c2 = palette[q_pixels[pixel_index] as usize];
					if n_max_colors > 256 {
						let c2_argb = ((c2.a as u32) << 24) | ((c2.r as u32) << 16) | ((c2.g as u32) << 8) | (c2.b as u32);
						q_pixels[pixel_index] = if has_semi_transparency {
							c2_argb
						} else {
							ditherable.get_color_index(c2_argb)
						};
					}

					r_pix = limtb[((r_pix - c2.r as u32) + (BLOCK_SIZE as u32)) as usize] as u32;
					g_pix = limtb[((g_pix - c2.g as u32) + (BLOCK_SIZE as u32)) as usize] as u32;
					b_pix = limtb[((b_pix - c2.b as u32) + (BLOCK_SIZE as u32)) as usize] as u32;
					a_pix = limtb[((a_pix - c2.a as u32) + (BLOCK_SIZE as u32)) as usize] as u32;

					let mut k = r_pix * 2;
					row1[cursor1 - DJ] = r_pix;
					r_pix += k;
					row1[cursor1 + DJ] += r_pix;
					r_pix += k;
					row1[cursor1] += r_pix;
					row0[cursor0 + DJ] += r_pix + k;

					k = g_pix * 2;
					row1[cursor1 + 1 - DJ] = g_pix;
					g_pix += k;
					row1[cursor1 + 1 + DJ] += g_pix;
					g_pix += k;
					row1[cursor1 + 1] += g_pix;
					row0[cursor0 + 1 + DJ] += g_pix + k;

					k = b_pix * 2;
					row1[cursor1 + 2 - DJ] = b_pix;
					b_pix += k;
					row1[cursor1 + 2 + DJ] += b_pix;
					b_pix += k;
					row1[cursor1 + 2] += b_pix;
					row0[cursor0 + 2 + DJ] += b_pix + k;

					k = a_pix * 2;
					row1[cursor1 + 3 - DJ] = a_pix;
					a_pix += k;
					row1[cursor1 + 3 + DJ] += a_pix;
					a_pix += k;
					row1[cursor1 + 3] += a_pix;
					row0[cursor0 + 3 + DJ] += a_pix + k;

					cursor0 += DJ;
					cursor1 -= DJ;
					pixel_index = (pixel_index as isize + dir) as usize;
				}

				if (i % 2) == 1 {
					pixel_index += width + 1;
				}

				dir *= -1;
				std::mem::swap(&mut row0, &mut row1);
			}
			return q_pixels.into_boxed_slice();
		}

		for i in 0..q_pixels.len() {
			q_pixels[i] = ditherable.dither_color_index(palette, pixels[i], i as i32) as u32;
		}

		q_pixels.into_boxed_slice()
	}
	
	pub fn process_image_pixels_truecolor(
		mut dest: ril::Image<ril::Rgba>,
		q_pixels: &[ril::Rgba],
		_has_semi_transparency: bool,
	) -> ril::Image<ril::Rgba> {
		let (w, h) = dest.dimensions();
		let w_usize = w as usize;
		let h_usize = h as usize;

		let mut pixel_index = 0;
		for y in 0..h_usize {
			for x in 0..w_usize {
				if pixel_index < q_pixels.len() {
					let rgba = q_pixels[pixel_index];
					pixel_index += 1;
					dest.set_pixel(x as u32, y as u32, rgba);
				}
			}
		}
		dest
	}

	pub fn process_image_pixels(
		dest: ril::Image<ril::Rgba>,
		palettes: &[ril::Rgba],
		q_pixels: &[u16],
		has_alpha: bool,
	) -> ProcessedImage {
		if palettes.len() > 256 {
			let mut q_pixels_rgba = vec![ril::Rgba::black(); q_pixels.len()];
			for i in 0..q_pixels.len() {
				q_pixels_rgba[i] = palettes[q_pixels[i] as usize];
			}
			return ProcessedImage::Image(Self::process_image_pixels_truecolor(dest, &*q_pixels_rgba, has_alpha));
		}
		
		let (w, h) = dest.dimensions();
		let q_pixels_u8: Vec<u8> = q_pixels.iter().map(|&p| p as u8).collect();

		// Fixed array `[u8; 4]` avoids allocating a `Vec` per palette color
		let palette_bytes: Vec<u8> = palettes.iter().flat_map(|c| {
			vec![c.r, c.g, c.b, c.a]
		}).collect();

		let mut buffer = Vec::new();
		apng_writer::add_image_palette(&mut buffer, &palette_bytes, &q_pixels_u8, w, h, has_alpha).expect("Failed to add image palette");

		ProcessedImage::Bytes(buffer)
	}

	pub fn grab_pixels(
		source: &ril::Image<ril::Rgba>,
		pixels: &mut [u32],
		semi_trans_count: &mut i32,
		transparent_color: &mut ril::Rgba,
		transparent_pixel_index: &mut i32,
		alpha_threshold: u8,
	) -> bool {
		let (bitmap_width, bitmap_height) = source.dimensions();
		*semi_trans_count = 0;
		*transparent_pixel_index = -1;

		let transparent_index = -1;
		let mut pixel_index = 0;

		for y in 0..bitmap_height {
			for x in 0..bitmap_width {
				let c = source.pixel(x, y);

				if c.a < 0xE0 && c.a > alpha_threshold {
					*semi_trans_count += 1;
				}

				let argb = ((c.a as u32) << 24) | ((c.r as u32) << 16) | ((c.g as u32) << 8) | (c.b as u32);
				if pixel_index < pixels.len() {
					pixels[pixel_index] = argb;
					pixel_index += 1;
				}
			}
		}

		if *semi_trans_count < 1 {
			return true;
		}

		for i in 0..pixels.len() {
			let argb_val = pixels[i];
			let a = ((argb_val >> 24) & 0xFF) as u8;
			let r = ((argb_val >> 16) & 0xFF) as u8;
			let g = ((argb_val >> 8) & 0xFF) as u8;
			let b = (argb_val & 0xFF) as u8;

			let mut c = ril::Rgba::new(r, g, b, a);
			let c1 = ril::Rgba::new(r, g, b, 0);

			if transparent_index > -1 && transparent_color.r == c1.r && transparent_color.g == c1.g && transparent_color.b == c1.b {
				c.a = 0;
			}

			if c.a < 0xE0 {
				if c.a == 0 {
					*transparent_pixel_index = i as i32;
					*transparent_color = c;
				}
			}
			pixels[i] = ((c.a as u32) << 24)
				| ((c.r as u32) << 16)
				| ((c.g as u32) << 8)
				| (c.b as u32);
		}

		true
	}
}
