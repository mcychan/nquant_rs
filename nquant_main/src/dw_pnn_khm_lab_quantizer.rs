/* Density-weighted pairwise nearest neighbor K-harmonic means algorithm with CIELAB color space advanced version
Copyright (c) 2026 Miller Cy Chan
* error measure; time used is proportional to number of bins squared - WJ */

use crate::pnn_lab_quantizer::PnnLabQuantizer;
use crate::cielab_convertor::CielabConvertor;
use palette::Lab;
use rayon::prelude::*;
use std::fmt;
use std::sync::Mutex;
use crate::bitmap_utilities;
use crate::trait_rs::{Ditherable, Quantizer};

pub struct DwPnnKhmLabQuantizer {
	base: PnnLabQuantizer, // Composition pattern replacing class inheritance
}

impl fmt::Display for DwPnnKhmLabQuantizer {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "Density-weighted pairwise nearest neighbor K-harmonic means algorithm with CIELAB color space")
	}
}

impl DwPnnKhmLabQuantizer {
	pub fn new() -> Self {
		Self {
			base: PnnLabQuantizer::new(),
		}
	}

	pub fn has_alpha(&self) -> bool {
		self.base.m_transparent_pixel_index >= 0
	}

	/// Refines the initial PNN palette using Density-Weighted K-harmonic means.
	pub fn refine_palette_with_dw_kh_means(
		&mut self,
		unique_labs: &[Lab],
		weights: &[f32],
		palettes: &mut Vec<ril::Rgba>,
		max_iterations: usize,
	) {
		let k = palettes.len();
		let mut centroids = vec![Lab::new(0.0, 0.0, 0.0); k];

		// Initialize centroids from the initial palette
		for i in 0..k {
			centroids[i] = self.base.get_lab(((palettes[i].a as u32) << 24)
				| ((palettes[i].r as u32) << 16)
				| ((palettes[i].g as u32) << 8)
				| palettes[i].b as u32);
		}

		let p = if self.base.has_semi_transparency { 2.5f32 } else { 3.0f32 }; // K-harmonic means power parameter

		for _iter in 0..max_iterations {
			let new_l = Mutex::new(vec![0.0f32; k]);
			let new_a = Mutex::new(vec![0.0f32; k]);
			let new_b = Mutex::new(vec![0.0f32; k]);
			let new_alpha = Mutex::new(vec![0.0f32; k]);
			let weight_sum = Mutex::new(vec![0.0f32; k]);

			// K-harmonic means update phase with density weighting using parallel iteration
			unique_labs.par_iter().enumerate().for_each(|(i, lab)| {
				let p1 = [lab.l, lab.a, lab.b];
				let mut distances = vec![0.0f32; k];
				let mut sum_inv_dist_p = 0.0f32;

				for j in 0..k {
					let p2 = [centroids[j].l, centroids[j].a, centroids[j].b];
					let mut dist = ((p1[0] - p2[0]).powi(2) + (p1[1] - p2[1]).powi(2) + (p1[2] - p2[2]).powi(2)).sqrt();
					if dist < 1e-5 {
						dist = 1e-5; // Prevent division by zero
					}

					let inv_dist_p = dist.powf(-p);
					distances[j] = inv_dist_p;
					sum_inv_dist_p += inv_dist_p;
				}

				let w = weights[i];
				for j in 0..k {
					let p2 = [centroids[j].l, centroids[j].a, centroids[j].b];
					let mut dist = ((p1[0] - p2[0]).powi(2) + (p1[1] - p2[1]).powi(2) + (p1[2] - p2[2]).powi(2)).sqrt();
					if dist < 1e-5 {
						dist = 1e-5;
					}

					// KHM membership weight factor
					let khm_weight = w * (dist.powf(-p - 2.0) / sum_inv_dist_p.powi(2));

					// Thread-safe accumulation for parallel loop
					let mut nl = new_l.lock().unwrap();
					let mut na = new_a.lock().unwrap();
					let mut nb = new_b.lock().unwrap();
					let mut n_alpha = new_alpha.lock().unwrap();
					let mut w_sum = weight_sum.lock().unwrap();

					nl[j] += lab.l * khm_weight;
					na[j] += lab.a * khm_weight;
					nb[j] += lab.b * khm_weight;
					n_alpha[j] += 255.0 * khm_weight; // alpha representation approximation
					w_sum[j] += khm_weight;
				}
			});

			let nl = new_l.lock().unwrap();
			let na = new_a.lock().unwrap();
			let nb = new_b.lock().unwrap();
			let n_alpha = new_alpha.lock().unwrap();
			let w_sum = weight_sum.lock().unwrap();

			let mut changed = false;
			for j in 0..k {
				if w_sum[j] > 1e-5 {
					let updated_lab = Lab::new(
						nl[j] / w_sum[j],
						na[j] / w_sum[j],
						nb[j] / w_sum[j],
					);

					centroids[j] = updated_lab;
					let alpha_val = (n_alpha[j] / w_sum[j]).clamp(0.0, 255.0) as u8;
					palettes[j] = CielabConvertor::lab_to_rgb(updated_lab, alpha_val);
					changed = true;
				}
			}

			if !changed {
				break;
			}
		}
	}

	/// Overrides Pnnquan workflow to apply density-weighted K-harmonic means refinement.
	pub fn pnnquan(&mut self, pixels: &[u32], palettes: &mut Vec<ril::Rgba>, n_max_colors: u32) {
		// Note: Delegates initial bin generation to base quantizer workflow, 
		// then extracts unique labs and weights to perform KHM refinement.
		let mut max_colors = n_max_colors;
		
		// Base bin extraction returning bins and maxbins count
		let (bins, maxbins) = self.base.get_bins(pixels, palettes, &mut max_colors);

		let mut unique_labs_list = Vec::new();
		let mut final_weights_list = Vec::new();

		// Loop bins to build synchronized uniqueLabs and weights arrays
		for i in 0..maxbins as usize {
			if let Some(ref bin) = bins[i] {
				unique_labs_list.push(Lab::new(bin.lc, bin.ac, bin.bc));
				final_weights_list.push(bin.cnt * (1.0f32 + (bin.lc / 100.0f32).abs()));
			}
		}

		let max_iterations = if max_colors <= 16 { 5 } else if max_colors <= 64 { 8 } else { 10 };
		self.refine_palette_with_dw_kh_means(
			&unique_labs_list,
			&final_weights_list,
			palettes,
			max_iterations,
		);
	}
}

impl Quantizer for DwPnnKhmLabQuantizer {
	fn quantize_image(
		&mut self,
		source: &ril::Image<ril::Rgba>,
		n_max_colors: &mut u32,
		frame_index: u32,
		dither: bool,
	) -> bitmap_utilities::ProcessedImage {
		self.base.quantize_image(&source, n_max_colors, frame_index, dither)
	}
}

impl Ditherable for DwPnnKhmLabQuantizer {
	fn get_color_index(&self, argb: u32) -> u32 {
		self.base.get_color_index(argb)
	}

	fn dither_color_index(&self, palette: &[ril::Rgba], argb: u32, index: i32) -> u16 {
		self.base.dither_color_index(&palette, argb, index)
	}
}