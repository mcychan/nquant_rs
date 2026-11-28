use std::fmt;
use crate::bitmap_utilities;

pub trait Quantizer : fmt::Display {
	fn quantize_image(&mut self, source: &ril::Image<ril::Rgba>, n_max_colors: &mut u32, frame_index: u32, dither: bool,) -> bitmap_utilities::ProcessedImage;
}

pub trait Ditherable {
	fn get_color_index(&self, argb: u32) -> u32;
	fn dither_color_index(&self, palette: &[ril::Rgba], argb: u32, index: i32) -> u16;
}
