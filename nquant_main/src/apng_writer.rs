use std::borrow::Cow;
use std::fs::File;
use std::io::{self, Write};
use std::sync::OnceLock;

pub struct ApngWriter {
	fps: u32,
	loop_count: bool,
	data: Vec<u8>,
}

const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

static CRC_TABLE: OnceLock<[u32; 256]> = OnceLock::new();

fn make_crc_table() -> [u32; 256] {
	let mut table = [0u32; 256];
	for n in 0..256 {
		let mut c = n as u32;
		for _ in 0..8 {
			if (c & 1) != 0 {
				c = 0xedb88320_u32 ^ (c >> 1);
			} else {
				c >>= 1;
			}
		}
		table[n] = c;
	}
	table
}

fn update_crc(mut crc: u32, buf: &[u8]) -> u32 {
	let table = CRC_TABLE.get_or_init(make_crc_table);
	for &byte in buf {
		crc = table[((crc as u8) ^ byte) as usize] ^ (crc >> 8);
	}
	crc
}

fn calculate_crc(buf: &[u8]) -> u32 {
	!update_crc(0xffffffff, buf)
}

fn to_uint32_big_endian(a: &[u8]) -> u32 {
	(a[3] as u32) + ((a[2] as u32) << 8) + ((a[1] as u32) << 16) + ((a[0] as u32) << 24)
}

fn from_uint16_big_endian(a: &mut [u8], n: u16) {
	a[0] = ((n >> 8) & 0xFF) as u8;
	a[1] = (n & 0xFF) as u8;
}

fn from_uint32_big_endian(a: &mut [u8], n: u32) {
	a[0] = ((n >> 24) & 0xFF) as u8;
	a[1] = ((n >> 16) & 0xFF) as u8;
	a[2] = ((n >> 8) & 0xFF) as u8;
	a[3] = (n & 0xFF) as u8;
}

fn png_iterator_first_chunk(bytes: &[u8]) -> usize {
	for (j, &sig) in PNG_SIGNATURE.iter().enumerate() {
		assert_eq!(bytes[j], sig, "Invalid PNG signature");
	}
	PNG_SIGNATURE.len()
}

fn png_iterator_next_chunk(bytes: &[u8], chunk_begin_loc: usize, chunk_type: &mut String) -> usize {
	let idx = chunk_begin_loc;
	let length = to_uint32_big_endian(&bytes[idx..idx + 4]);
	let type_str = String::from_utf8_lossy(&bytes[idx + 4..idx + 8]).to_string();
	*chunk_type = type_str;
	chunk_begin_loc + length as usize + 12
}

fn create_ac_tl_chunk(bytes: &mut Vec<u8>, frame_size: i32, loop_val: i32) {
	let length: u32 = 8;
	bytes.resize((length + 12) as usize, 0);
	let mut idx = 0;

	from_uint32_big_endian(&mut bytes[idx..idx + 4], length);
	idx += 4;

	bytes[idx] = b'a';
	bytes[idx + 1] = b'c';
	bytes[idx + 2] = b'T';
	bytes[idx + 3] = b'L';
	idx += 4;

	from_uint32_big_endian(&mut bytes[idx..idx + 4], frame_size as u32);
	idx += 4;

	// 0 = infinite loop, 1 = play once (APNG spec)
	from_uint32_big_endian(&mut bytes[idx..idx + 4], loop_val.max(0) as u32);
	idx += 4;

	let crc_val = calculate_crc(&bytes[4..length as usize + 8]);
	from_uint32_big_endian(&mut bytes[idx..idx + 4], crc_val);
}

fn create_fc_tl_chunk(bytes: &mut Vec<u8>, seq: i32, width: u32, height: u32, fps: u16) {
	let length: u32 = 26;
	bytes.resize((length + 12) as usize, 0);
	let mut idx = 0;

	from_uint32_big_endian(&mut bytes[idx..idx + 4], length);
	idx += 4;

	bytes[idx] = b'f';
	bytes[idx + 1] = b'c';
	bytes[idx + 2] = b'T';
	bytes[idx + 3] = b'L';
	idx += 4;

	from_uint32_big_endian(&mut bytes[idx..idx + 4], seq as u32);
	idx += 4;

	from_uint32_big_endian(&mut bytes[idx..idx + 4], width);
	idx += 4;

	from_uint32_big_endian(&mut bytes[idx..idx + 4], height);
	idx += 4;

	from_uint32_big_endian(&mut bytes[idx..idx + 4], 0);
	idx += 4;
	from_uint32_big_endian(&mut bytes[idx..idx + 4], 0);
	idx += 4;
	from_uint16_big_endian(&mut bytes[idx..idx + 2], 4);
	idx += 2;
	from_uint16_big_endian(&mut bytes[idx..idx + 2], fps);
	idx += 2;

	bytes[idx] = 0;
	bytes[idx + 1] = 0;
	idx += 2;

	let crc_val = calculate_crc(&bytes[4..length as usize + 8]);
	from_uint32_big_endian(&mut bytes[idx..idx + 4], crc_val);
}

fn seek_chunk(bytes: &[u8], chunk_type: &str, idx: usize) -> (usize, usize) {
	let mut next_chunk_start_idx = idx;
	loop {
		let mut c_type = String::new();
		let next_chunk_end_idx = png_iterator_next_chunk(bytes, next_chunk_start_idx, &mut c_type);
		if next_chunk_end_idx >= bytes.len() {
			return (idx, idx);
		}
		if c_type == chunk_type {
			return (next_chunk_start_idx, next_chunk_end_idx);
		}
		next_chunk_start_idx = next_chunk_end_idx;
	}
}

fn seek_chunks(bytes: &[u8], chunk_type: &str, idx: usize) -> Vec<(usize, usize)> {
	let mut next_chunk_start_idx = idx;
	let mut result = Vec::new();
	loop {
		let mut c_type = String::new();
		let next_chunk_end_idx = png_iterator_next_chunk(bytes, next_chunk_start_idx, &mut c_type);
		if next_chunk_end_idx >= bytes.len() {
			return result;
		}
		if c_type == chunk_type {
			result.push((next_chunk_start_idx, next_chunk_end_idx));
		}
		next_chunk_start_idx = next_chunk_end_idx;
	}
}

fn convert_8bit_to_4bit(q_pixels: &[u8], rows: usize, cols: usize) -> Vec<u8> {
	let q4bit_pixels_cols = (cols as f64 / 2.0).ceil() as usize;
	let mut q4bit_pixels = vec![0u8; rows * q4bit_pixels_cols];
	for y in 0..rows {
		for x in 0..cols {
			let index = q_pixels[y * cols + x];
			let nibble_idx = y * q4bit_pixels_cols + (x / 2);
			let nibbles = &mut q4bit_pixels[nibble_idx];
			if (x & 1) == 0 {
				*nibbles &= 0x0F;
				*nibbles |= index << 4;
			} else {
				*nibbles &= 0xF0;
				*nibbles |= index & 0x0F;
			}
		}
	}
	q4bit_pixels
}

fn convert_8bit_to_1bit(q_pixels: &[u8], rows: usize, cols: usize) -> Vec<u8> {
	let row_bytes = (cols + 7) / 8;
	let mut q1bit_pixels = vec![0u8; rows * row_bytes];
	for y in 0..rows {
		for x in 0..cols {
			let index = q_pixels[y * cols + x] & 1;
			let byte_idx = y * row_bytes + (x / 8);
			let bit_pos = 7 - (x % 8);
			if index != 0 {
				q1bit_pixels[byte_idx] |= 1 << bit_pos;
			}
		}
	}
	q1bit_pixels
}

/// Shared core encoding logic
fn encode_png<'a, F>(
	bytes: &'a mut Vec<u8>,
	width: u32,
	height: u32,
	pixels: &[u8],
	color_type: png::ColorType,
	bit_depth: png::BitDepth,
	configure: F,
) -> io::Result<()>
where
	F: FnOnce(&mut png::Encoder<'a, &'a mut Vec<u8>>),
{
	bytes.clear();
	let mut encoder = png::Encoder::new(bytes, width, height);
	encoder.set_color(color_type);
	encoder.set_depth(bit_depth);
	encoder.set_compression(png::Compression::Best);
	
	// Apply any extra settings (like palette/tRNS)
	configure(&mut encoder);

	let mut writer = encoder.write_header()?;
	writer.write_image_data(pixels)?;
	Ok(())
}

/// Encodes a standard image into PNG bytes with best compression.
pub fn add_image(
	bytes: &mut Vec<u8>,
	width: u32,
	height: u32,
	pixels: &[u8],
	color_type: png::ColorType,
	bit_depth: png::BitDepth,
) -> io::Result<()> {
	encode_png(bytes, width, height, pixels, color_type, bit_depth, |_| {})
}

/// Encodes an indexed image with palette and optional transparency (tRNS)
pub fn add_image_palette(
	bytes: &mut Vec<u8>,
	palette: &[u8],
	q_pixels: &[u8],
	width: u32,
	height: u32,
	has_transparent: bool,
) -> io::Result<()> {
	let palette_rows = palette.len() / 4;

	let (bit_depth, pixel_data): (_, Cow<[u8]>) = if palette_rows <= 2 {
		(png::BitDepth::One, Cow::Owned(convert_8bit_to_1bit(q_pixels, height as usize, width as usize)))
	} else if palette_rows <= 16 {
		(png::BitDepth::Four, Cow::Owned(convert_8bit_to_4bit(q_pixels, height as usize, width as usize)))
	} else {
		(png::BitDepth::Eight, Cow::Borrowed(q_pixels))
	};

	let mut rgb_palette = Vec::with_capacity(palette_rows * 3);
	let mut alpha_palette = Vec::with_capacity(if has_transparent { palette_rows } else { 0 });

	for rgba in palette.chunks_exact(4) {
		rgb_palette.extend_from_slice(&rgba[..3]);
		if has_transparent {
			alpha_palette.push(rgba[3]);
		}
	}

	encode_png(
		bytes,
		width,
		height,
		&pixel_data,
		png::ColorType::Indexed,
		bit_depth,

		|encoder| {
			encoder.set_palette(&rgb_palette);
			if has_transparent && alpha_palette.iter().any(|&a| a < 255) {
				encoder.set_trns(&alpha_palette);
			}
		},
	)
}

fn build_fdat_chunk(png_bytes: &[u8], idat_range: (usize, usize), seq: &mut u32) -> Vec<u8> {
	let mut fdat_chunk_bytes = png_bytes[idat_range.0..idat_range.1].to_vec();
	let fd_len = to_uint32_big_endian(&fdat_chunk_bytes[0..4]);

	let mut fd_len_bytes = [0u8; 4];
	from_uint32_big_endian(&mut fd_len_bytes, fd_len + 4);
	fdat_chunk_bytes[0..4].copy_from_slice(&fd_len_bytes);

	fdat_chunk_bytes[4] = b'f';
	fdat_chunk_bytes[5] = b'd';

	let mut index_bytes = [0u8; 4];
	from_uint32_big_endian(&mut index_bytes, *seq);
	*seq += 1;
	fdat_chunk_bytes.splice(8..8, index_bytes);

	let crc_idx = fdat_chunk_bytes.len() - 4;
	let crc_val = calculate_crc(&fdat_chunk_bytes[4..fdat_chunk_bytes.len() - 4]);
	let mut crc_bytes = [0u8; 4];
	from_uint32_big_endian(&mut crc_bytes, crc_val);
	fdat_chunk_bytes[crc_idx..].copy_from_slice(&crc_bytes);

	assert_eq!((idat_range.1 - idat_range.0 + 4), fdat_chunk_bytes.len());
	fdat_chunk_bytes
}

impl ApngWriter {
	pub fn new(fps: i32, loop_anim: bool) -> Self {
		Self {
			fps: fps as u32,
			loop_count: loop_anim,
			data: Vec::new(),
		}
	}

	pub fn add_images(&mut self, png_list: &[Vec<u8>]) -> bool {
		if png_list.is_empty() {
			return false;
		}

		self.data = png_list[0].clone();
		if png_list.len() < 2 {
			return false;
		}

		let idx = png_iterator_first_chunk(&self.data);
		let next_chunk_range = seek_chunk(&self.data, "IHDR", idx);
		let mut next_chunk_start_idx = next_chunk_range.1;

		if next_chunk_start_idx < self.data.len() {
			// Insert acTL right after IHDR (before any PLTE / tRNS / IDAT chunks)
			let mut actl_chunk_bytes = Vec::new();
			create_ac_tl_chunk(&mut actl_chunk_bytes, png_list.len() as i32, if self.loop_count { 0 } else { 1 });
			self.data.splice(next_chunk_start_idx..next_chunk_start_idx, actl_chunk_bytes);

			// Locate the first IDAT chunk so fcTL for frame 0 precedes image data
			next_chunk_start_idx = seek_chunk(&self.data, "IDAT", next_chunk_start_idx).0;

			let mut seq: u32 = 0;
			for (i, png_bytes) in png_list.iter().enumerate() {
				print!("\r{} of {} completed.", i, png_list.len());
				let _ = io::stdout().flush();

				if i > 0 {
					let width = to_uint32_big_endian(&png_bytes[idx + 8..idx + 12]);
					let height = to_uint32_big_endian(&png_bytes[idx + 12..idx + 16]);

					let mut fctl_chunk_bytes = Vec::new();
					create_fc_tl_chunk(&mut fctl_chunk_bytes, seq as i32, width, height, self.fps as u16);
					seq += 1;

					// Insert fcTL before the trailing IEND chunk (12 bytes)
					let fc_pos = self.data.len() - 12;
					self.data.splice(fc_pos..fc_pos, fctl_chunk_bytes);

					// Convert each IDAT chunk of frame i into an fdAT chunk before IEND
					let idat_chunks = seek_chunks(png_bytes, "IDAT", idx);
					for idat in idat_chunks {
						let fdat_chunk_bytes = build_fdat_chunk(png_bytes, idat, &mut seq);
						let fdat_pos = self.data.len() - 12;
						self.data.splice(fdat_pos..fdat_pos, fdat_chunk_bytes);
					}
				} else {
					let width = to_uint32_big_endian(&self.data[idx + 8..idx + 12]);
					let height = to_uint32_big_endian(&self.data[idx + 12..idx + 16]);

					let mut fctl_chunk_bytes = Vec::new();
					create_fc_tl_chunk(&mut fctl_chunk_bytes, seq as i32, width, height, self.fps as u16);
					seq += 1;

					let fc_pos = next_chunk_start_idx;
					self.data.splice(fc_pos..fc_pos, fctl_chunk_bytes);
				}
			}
			println!("\rWell done!!!                                                 ");
			return true;
		}
		false
	}

	pub fn save(&self, dest_path: &str) -> io::Result<()> {
		let mut file = File::create(dest_path)?;
		file.write_all(&self.data)
	}
}