/* Distributed Batch Learning Growing Neural Gas algorithm with CIELAB color space
Copyright (c) 2026 Miller Cy Chan
 * Siow, C. Z., Saputra, A. A., Obo, T., & Kubota, N. (2024).
 * Distributed batch learning of growing neural gas for quick and efficient clustering.
 * Mathematics, 12(12), 1909. */

use crate::bitmap_utilities::{BitmapUtilities, ProcessedImage};
use crate::blue_noise::BlueNoise;
use crate::cielab_convertor::CielabConvertor;
use crate::ga::nsga_iii::seed_worker_threads;
use crate::gilbert_curve::GilbertCurve;
use crate::pnn_quantizer::{ALPHA_THRESHOLD, COEFFICIENTS, TRANS_RATE};
use crate::trait_rs::{Ditherable, Quantizer};
use palette::Lab;
use rand::{rngs::StdRng, RngExt, SeedableRng};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Mutex, RwLock};

const PR_DEFAULT: f32 = 0.299;
const PG_DEFAULT: f32 = 0.587;
const PB_DEFAULT: f32 = 0.114;
const PA_DEFAULT: f32 = 0.3333;

const EPOCHS_DEFAULT: usize = 20;
const MAX_AGE_DEFAULT: i32 = 10;

#[derive(Clone, Debug)]
pub struct GngNode {
	pub weight: Vec<f64>,
	pub error: f64,
	pub age: i32,
	pub neighbors: Vec<(usize, i32)>,
}

impl GngNode {
	pub fn new(weight: Vec<f64>) -> Self {
		Self {
			weight,
			error: 0.0,
			age: 0,
			neighbors: Vec::new(),
		}
	}

	pub fn distance(&self, other_weight: &[f64]) -> f64 {
		self.weight
			.iter()
			.zip(other_weight.iter())
			.map(|(a, b)| {
				let d = a - b;
				d * d
			})
			.sum()
	}

	pub fn no_neighbor(&self) -> bool {
		self.neighbors.is_empty()
	}

	pub fn add_neighbor(&mut self, neighbor_idx: usize) {
		if let Some((_, age)) = self.neighbors.iter_mut().find(|(idx, _)| *idx == neighbor_idx) {
			*age = 0;
		} else {
			self.neighbors.push((neighbor_idx, 0));
		}
	}

	pub fn remove_neighbor(&mut self, neighbor_idx: usize) {
		self.neighbors.retain(|(idx, _)| *idx != neighbor_idx);
	}

	pub fn increment_age(&mut self) {
		for (_, age) in &mut self.neighbors {
			*age += 1;
		}
	}

	pub fn remove_neighbor_by_age(&mut self, max_age: i32) {
		self.neighbors.retain(|(_, age)| *age <= max_age);
	}

	pub fn find_neighbor_by_max_error(&self, nodes: &[GngNode]) -> Option<usize> {
		self.neighbors
			.iter()
			.filter_map(|(idx, _)| nodes.get(*idx).map(|n| (*idx, n.error)))
			.max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
			.map(|(idx, _)| idx)
	}
}

pub struct DblGNGQuantizer {
	starting_points: usize,
	learning_rate: f64,
	m_divn: f64,
	max_nodes: usize,
	epochs: usize,
	max_age: i32,
	pr: f32,
	pg: f32,
	pb: f32,
	pa: f32,
	enforced_dither: bool,
	pub(crate) has_semi_transparency: bool,
	pub(crate) transparent_pixel_index: i32,
	pub(crate) transparent_color: ril::Rgba,
	pub(crate) is_ga: bool,
	nodes: Vec<GngNode>,
	samples: Vec<GngNode>,
	unique_samples: Vec<GngNode>,
	std_dev_samples: Vec<GngNode>,
	pub(crate) saliencies: Option<Vec<f32>>,
	histogram: HashMap<u32, usize>,
	pub(crate) pixel_map: RwLock<HashMap<u32, Lab>>,
	pub(crate) nearest_map: RwLock<HashMap<u32, u16>>,
	pub(crate) closest_map: RwLock<HashMap<u32, Vec<u16>>>,
	pub(crate) m_palette: Option<Vec<ril::Rgba>>,
	pub(crate) dither: bool,
	rng: StdRng,
}

impl Default for DblGNGQuantizer {
	fn default() -> Self {
		Self::new()
	}
}

impl fmt::Display for DblGNGQuantizer {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "Distributed Batch Learning Growing Neural Gas")
	}
}

impl DblGNGQuantizer {
	pub fn new() -> Self {
		Self {
			starting_points: 2,
			learning_rate: 0.002,
			m_divn: 0.0,
			max_nodes: 256,
			epochs: EPOCHS_DEFAULT,
			max_age: MAX_AGE_DEFAULT,
			pr: PR_DEFAULT,
			pg: PG_DEFAULT,
			pb: PB_DEFAULT,
			pa: PA_DEFAULT,
			enforced_dither: true,
			has_semi_transparency: false,
			transparent_pixel_index: -1,
			transparent_color: ril::Rgba::new(255, 255, 255, 0),
			is_ga: false,
			nodes: Vec::new(),
			samples: Vec::new(),
			unique_samples: Vec::new(),
			std_dev_samples: Vec::new(),
			saliencies: None,
			histogram: HashMap::new(),
			pixel_map: RwLock::new(HashMap::new()),
			nearest_map: RwLock::new(HashMap::new()),
			closest_map: RwLock::new(HashMap::new()),
			m_palette: None,
			dither: true,
			rng: StdRng::seed_from_u64(0),
		}
	}

	pub fn from_quantizer(quantizer: &Self) -> Self {
		let seed = quantizer.saliencies.as_ref().map_or(0, |s| s.len()) as u64;
		Self {
			starting_points: quantizer.starting_points,
			learning_rate: quantizer.learning_rate,
			m_divn: quantizer.m_divn,
			max_nodes: quantizer.max_nodes,
			epochs: quantizer.epochs,
			saliencies: quantizer.saliencies.clone(),
			histogram: HashMap::new(),
			pixel_map: RwLock::new(quantizer.pixel_map.read().unwrap().clone()),
			nearest_map: RwLock::new(HashMap::new()),
			closest_map: RwLock::new(HashMap::new()),
			m_palette: quantizer.m_palette.clone(),
			transparent_pixel_index: quantizer.transparent_pixel_index,
			transparent_color: quantizer.transparent_color,
			has_semi_transparency: quantizer.has_semi_transparency,
			is_ga: true,
			nodes: vec![],
			samples: vec![],
			unique_samples: vec![],
			pr: quantizer.pr,
			pg: quantizer.pg,
			pb: quantizer.pb,
			pa: quantizer.pa,
			dither: quantizer.dither,
			max_age: 0,
			enforced_dither: false,
			std_dev_samples: vec![],
			rng: StdRng::seed_from_u64(seed),
		}
	}

	pub fn is_ga(&self) -> bool {
		self.is_ga
	}

	pub fn has_alpha(&self) -> bool {
		self.transparent_pixel_index >= 0
	}

	pub fn set_params(&mut self, learning_rate: f64, starting_points: usize) {
		self.learning_rate = learning_rate_clamp(learning_rate);
		self.starting_points = starting_points.max(2);
		self.closest_map.write().unwrap().clear();
		self.nearest_map.write().unwrap().clear();
	}

	pub fn clear(&mut self) {
		if let Some(ref mut sals) = self.saliencies {
			sals.clear();
		}
		self.closest_map.write().unwrap().clear();
		self.nearest_map.write().unwrap().clear();
	}

	fn calculate_starting_points(&self) -> usize {
		let k = if self.transparent_pixel_index >= 0 || self.max_nodes > 32 {
			6.5
		} else {
			10.0
		};
		let continuous_points = (self.max_nodes as f64) * (-k * self.learning_rate).exp();
		let no_of_starting_points = continuous_points.round() as usize;

		let min_floor = if self.transparent_pixel_index >= 0 { 8 } else { 2 };
		let max_ceiling = (self.max_nodes / 4).max(2);

		no_of_starting_points.clamp(min_floor, max_ceiling)
	}

	fn calculate_balanced_learning_rate(&self) -> f64 {
		const EPSILON_BASE: f64 = 0.12;
		let std_dev_size = self.std_dev_samples.len();
		if std_dev_size == 0 {
			return EPSILON_BASE;
		}
		let ratio = (self.max_nodes as f64) / (std_dev_size as f64);
		let adaptive_lr = EPSILON_BASE * ratio.sqrt();
		adaptive_lr.clamp(0.015, 0.080)
	}

	pub(crate) fn get_lab(&self, argb: u32) -> Lab {
		if let Some(lab) = self.pixel_map.read().unwrap().get(&argb) {
			*lab
		} else {
			let c = BitmapUtilities::rgba_from_argb(argb);
			let lab = CielabConvertor::rgb_to_lab(&c);
			self.pixel_map.write().unwrap().insert(argb, lab);
			lab
		}
	}

	fn initialize_distributed_node(&mut self, samples: &[GngNode], no_of_starting_points: usize) {
		if samples.is_empty() {
			panic!("Sample list cannot be empty.");
		}

		let actual_starting_points = no_of_starting_points.min(samples.len()).max(2);
		self.max_age = self
			.max_age
			.max((actual_starting_points as i32) * ((self.epochs as i32) / 10));

		let seed = samples.len() as u64;
		self.rng = StdRng::seed_from_u64(seed);
		seed_worker_threads(seed);

		self.nodes.clear();
		let mut chosen_indices = HashSet::new();

		while self.nodes.len() < actual_starting_points {
			let idx = self.rng.random_range(0..samples.len());
			if chosen_indices.insert(idx) {
				self.nodes.push(GngNode::new(samples[idx].weight.clone()));
			}
		}

		let count = self.nodes.len();
		for i in 0..count {
			let next = (i + 1) % count;
			self.nodes[i].add_neighbor(next);
			self.nodes[next].add_neighbor(i);
		}
	}

	fn find_best_winner(
		sample_weight: &[f64],
		snapshot: &[GngNode],
		error_accum: &Mutex<Vec<f64>>,
	) -> Option<usize> {
		let mut best_idx: Option<usize> = None;
		let mut min_dist = f64::MAX;

		for (idx, node) in snapshot.iter().enumerate() {
			let d = node.distance(sample_weight);
			if d < min_dist {
				min_dist = d;
				best_idx = Some(idx);
			}
		}

		if let Some(winner_idx) = best_idx {
			if let Ok(mut errors) = error_accum.lock() {
				if let Some(err) = errors.get_mut(winner_idx) {
					*err += min_dist;
				}
			}
		}

		best_idx
	}

	fn insert_new_node_weighted(&mut self, assignments: &HashMap<usize, Vec<Vec<f64>>>) {
		let q_idx_opt = (0..self.nodes.len()).max_by(|&a_idx, &b_idx| {
			let err_a = assignments
				.get(&a_idx)
				.filter(|c| !c.is_empty())
				.map(|c| self.nodes[a_idx].error / (1.0 + c.len() as f64).ln())
				.unwrap_or(0.0);
			let err_b = assignments
				.get(&b_idx)
				.filter(|c| !c.is_empty())
				.map(|c| self.nodes[b_idx].error / (1.0 + c.len() as f64).ln())
				.unwrap_or(0.0);
			err_a.partial_cmp(&err_b).unwrap_or(std::cmp::Ordering::Equal)
		});

		let Some(q_idx) = q_idx_opt else {
			return;
		};
		if self.nodes[q_idx].no_neighbor() {
			return;
		}
		let Some(f_idx) = self.nodes[q_idx].find_neighbor_by_max_error(&self.nodes) else {
			return;
		};

		let weight_len = self.nodes[q_idx].weight.len();
		let new_weight: Vec<f64> = (0..weight_len)
			.map(|i| (self.nodes[q_idx].weight[i] + self.nodes[f_idx].weight[i]) / 2.0)
			.collect();

		let r_idx = self.nodes.len();
		self.nodes.push(GngNode::new(new_weight));

		self.nodes[q_idx].remove_neighbor(f_idx);
		self.nodes[f_idx].remove_neighbor(q_idx);

		self.nodes[q_idx].add_neighbor(r_idx);
		self.nodes[f_idx].add_neighbor(r_idx);
		self.nodes[r_idx].add_neighbor(q_idx);
		self.nodes[r_idx].add_neighbor(f_idx);

		self.nodes[q_idx].error *= 0.5;
		self.nodes[f_idx].error *= 0.5;
		let half_q_err = self.nodes[q_idx].error;
		self.nodes[r_idx].error = half_q_err;
	}

	fn update_node_weights_adaptive(
		nodes: &mut [GngNode],
		assignments: &HashMap<usize, Vec<Vec<f64>>>,
		base_learning_rate: f64,
		progress: f64,
	) {
		let mut entries: Vec<(usize, &Vec<Vec<f64>>)> =
			assignments.iter().map(|(&k, v)| (k, v)).collect();

		entries.par_iter_mut().for_each(|(node_idx, cluster)| {
			if cluster.is_empty() || *node_idx >= nodes.len() {
				return;
			}
			let weight_len = nodes[*node_idx].weight.len();
			let mut mean = vec![0.0_f64; weight_len];
			for sample_w in cluster.iter() {
				for (j, &val) in sample_w.iter().enumerate() {
					if j < weight_len {
						mean[j] += val;
					}
				}
			}
			let inv_len = 1.0 / (cluster.len() as f64);
			for m in &mut mean {
				*m *= inv_len;
			}

			let _ = (base_learning_rate, progress);
		});

		for (node_idx, cluster) in assignments {
			if cluster.is_empty() || *node_idx >= nodes.len() {
				continue;
			}
			let weight_len = nodes[*node_idx].weight.len();
			let mut mean = vec![0.0_f64; weight_len];
			for sample_w in cluster {
				for (j, &val) in sample_w.iter().enumerate() {
					if j < weight_len {
						mean[j] += val;
					}
				}
			}
			let inv_len = 1.0 / (cluster.len() as f64);
			for m in &mut mean {
				*m *= inv_len;
			}

			if progress < 0.4 {
				let current_lr = base_learning_rate * (1.0 - progress);
				for j in 0..weight_len {
					nodes[*node_idx].weight[j] += current_lr * (mean[j] - nodes[*node_idx].weight[j]);
				}
			} else {
				let snap_factor = (progress - 0.4) / 0.6;
				for j in 0..weight_len {
					nodes[*node_idx].weight[j] += snap_factor * (mean[j] - nodes[*node_idx].weight[j]);
				}
			}
		}
	}

	fn manage_graph_topology(
		&mut self,
		assignments: &HashMap<usize, Vec<Vec<f64>>>,
		remaining_epochs: usize,
		age_limit: i32,
	) {
		for node in &mut self.nodes {
			node.increment_age();
		}

		let mut new_edges = Vec::new();
		for (&first_winner, samples_in_cluster) in assignments {
			if samples_in_cluster.is_empty() || first_winner >= self.nodes.len() {
				continue;
			}
			let anchor_sample = &samples_in_cluster[0];
			let mut second_winner: Option<usize> = None;
			let mut min_dist2 = f64::MAX;

			for (idx, potential_second) in self.nodes.iter().enumerate() {
				if idx == first_winner {
					continue;
				}
				let dist = potential_second.distance(anchor_sample);
				if dist < min_dist2 {
					min_dist2 = dist;
					second_winner = Some(idx);
				}
			}

			if let Some(second_idx) = second_winner {
				new_edges.push((first_winner, second_idx));
			}
		}

		for (a, b) in new_edges {
			self.nodes[a].add_neighbor(b);
			self.nodes[b].add_neighbor(a);
		}

		for node in &mut self.nodes {
			node.remove_neighbor_by_age(age_limit);
		}

		let mut keep_mask = vec![true; self.nodes.len()];
		for (idx, node) in self.nodes.iter().enumerate() {
			if node.no_neighbor() {
				let has_samples = assignments
					.get(&idx)
					.map(|c| !c.is_empty())
					.unwrap_or(false);
				if !has_samples {
					keep_mask[idx] = false;
				}
			}
		}

		if !keep_mask.iter().all(|&k| k) {
			let mut index_remap = HashMap::new();
			let mut compacted = Vec::with_capacity(self.nodes.len());
			for (old_idx, node) in self.nodes.drain(..).enumerate() {
				if keep_mask[old_idx] {
					let new_idx = compacted.len();
					index_remap.insert(old_idx, new_idx);
					compacted.push(node);
				}
			}
			for node in &mut compacted {
				node.neighbors = node
					.neighbors
					.iter()
					.filter_map(|&(old_n, age)| index_remap.get(&old_n).map(|&new_n| (new_n, age)))
					.collect();
			}
			self.nodes = compacted;
		}

		let missing_nodes = (self.max_nodes as isize) - (self.nodes.len() as isize);
		if missing_nodes > 0 && remaining_epochs > 0 {
			let target_insertions = ((missing_nodes as f64) / (remaining_epochs as f64)).ceil() as usize;
			for _ in 0..target_insertions {
				if self.nodes.len() < self.max_nodes {
					self.insert_new_node_weighted(assignments);
				} else {
					break;
				}
			}
		}
	}

	fn train_batch(&mut self, primary_samples: &[GngNode], total_epochs: usize) {
		let balanced_lr = self.calculate_balanced_learning_rate();
		let starting_points = self.calculate_starting_points();

		self.initialize_distributed_node(primary_samples, starting_points);
		let growth_epochs = ((total_epochs as f64) * 0.7) as usize;

		// PHASE 2: TOPOLOGY GROWTH
		for epoch in 0..growth_epochs {
			for node in &mut self.nodes {
				node.error = 0.0;
			}
			let snapshot = self.nodes.clone();
			let error_accum = Mutex::new(vec![0.0_f64; snapshot.len()]);
			let mut assignments: HashMap<usize, Vec<Vec<f64>>> = HashMap::new();

			for sample in &self.std_dev_samples {
				if let Some(winner_idx) = Self::find_best_winner(&sample.weight, &snapshot, &error_accum) {
					assignments
						.entry(winner_idx)
						.or_default()
						.push(sample.weight.clone());
				}
			}

			if let Ok(errors) = error_accum.lock() {
				for (idx, &err) in errors.iter().enumerate() {
					if idx < self.nodes.len() {
						self.nodes[idx].error = err;
					}
				}
			}

			let progress = (epoch as f64) / (growth_epochs.max(1) as f64);
			Self::update_node_weights_adaptive(&mut self.nodes, &assignments, balanced_lr, progress);
			self.manage_graph_topology(&assignments, growth_epochs - epoch, 20);
		}

		// PHASE 3: FINAL CENTROID TUNING
		let tuning_epochs = total_epochs.saturating_sub(growth_epochs);
		for epoch in 0..tuning_epochs {
			let snapshot = self.nodes.clone();
			let error_accum = Mutex::new(vec![0.0_f64; snapshot.len()]);

			let real_assignments: HashMap<usize, Vec<Vec<f64>>> = primary_samples
				.par_iter()
				.fold(HashMap::<usize, Vec<Vec<f64>>>::new, |mut local_map, sample| {
					if let Some(winner_idx) = Self::find_best_winner(&sample.weight, &snapshot, &error_accum) {
						local_map
							.entry(winner_idx)
							.or_default()
							.push(sample.weight.clone());
					}
					local_map
				})
				.reduce(HashMap::new, |mut acc, local_map| {
					for (node_idx, mut cluster) in local_map {
						acc.entry(node_idx).or_default().append(&mut cluster);
					}
					acc
				});

			let mut entries: Vec<(usize, &Vec<Vec<f64>>)> =
				real_assignments.iter().map(|(&k, v)| (k, v)).collect();
			let computed_means: Vec<(usize, Vec<f64>)> = entries
				.par_iter_mut()
				.filter_map(|(node_idx, cluster)| {
					if cluster.is_empty() || *node_idx >= self.nodes.len() {
						return None;
					}
					let weight_len = self.nodes[*node_idx].weight.len();
					let mut true_mean = vec![0.0_f64; weight_len];
					for w in cluster.iter() {
						for (j, &val) in w.iter().enumerate() {
							if j < weight_len {
								true_mean[j] += val;
							}
						}
					}
					let inv_len = 1.0 / (cluster.len() as f64);
					for m in &mut true_mean {
						*m *= inv_len;
					}
					Some((*node_idx, true_mean))
				})
				.collect();

			for (node_idx, true_mean) in computed_means {
				self.nodes[node_idx].weight = true_mean;
			}

			let max_age_limit = self.max_age;
			self.manage_graph_topology(&real_assignments, self.epochs.saturating_sub(epoch), max_age_limit);
		}
	}

	fn build_palette_from_nodes(&self, n_max_colors: usize) -> Vec<ril::Rgba> {
		let mut palette = Vec::with_capacity(n_max_colors);
		for node in self.nodes.iter().take(n_max_colors) {
			let l = node.weight.first().copied().unwrap_or(0.0) as f32;
			let a = node.weight.get(1).copied().unwrap_or(0.0) as f32;
			let b = node.weight.get(2).copied().unwrap_or(0.0) as f32;
			let alpha = if self.has_semi_transparency || self.has_alpha() {
				node.weight.get(3).copied().unwrap_or(255.0).clamp(0.0, 255.0) as u8
			} else {
				255
			};
			let lab = Lab::new(l, a, b);
			let rgba = CielabConvertor::lab_to_rgb(lab, alpha);
			palette.push(ril::Rgba::new(rgba.r, rgba.g, rgba.b, alpha));
		}
		while palette.len() < n_max_colors {
			palette.push(ril::Rgba::default());
		}
		palette
	}

	pub fn gngquan(&mut self, pixels: &[u32], _width: u32, _height: u32, n_max_colors: &mut u32) -> Vec<ril::Rgba> {
		self.max_nodes = (*n_max_colors as usize).max(2);
		let mut palette = vec![ril::Rgba::default(); *n_max_colors as usize];

		if self.samples.is_empty() {
			for &argb in pixels {
				let is_registered = self.pixel_map.read().unwrap().contains_key(&argb);
				let lab1 = self.get_lab(argb);
				let current_weight = if self.has_alpha() {
					let alpha = ((argb >> 24) & 0xFF) as u8;
					vec![lab1.l as f64, lab1.a as f64, lab1.b as f64, alpha as f64]
				} else {
					vec![lab1.l as f64, lab1.a as f64, lab1.b as f64]
				};

				self.samples.push(GngNode::new(current_weight.clone()));
				if !is_registered {
					self.unique_samples.push(GngNode::new(current_weight));
				}
				*self.histogram.entry(argb).or_insert(0) += 1;
			}

			if self.pixel_map.read().unwrap().len() <= (*n_max_colors as usize) {
				*n_max_colors = self.pixel_map.read().unwrap().len() as u32;
				palette.truncate(*n_max_colors as usize);
				for (k, (&argb, _)) in self.pixel_map.read().unwrap().iter().enumerate() {
					let r = ((argb >> 16) & 0xFF) as u8;
					let g = ((argb >> 8) & 0xFF) as u8;
					let b = (argb & 0xFF) as u8;
					let a = ((argb >> 24) & 0xFF) as u8;
					palette[k] = ril::Rgba::new(r, g, b, a);
					if k > 0 && a == 0 {
						palette.swap(0, k);
					}
				}
				return palette;
			}

			self.m_divn = ((*n_max_colors as f64) / (self.pixel_map.read().unwrap().len() as f64)).min(0.9);
			if self.has_semi_transparency {
				self.m_divn *= -1.0;
			}

			for (&argb, &count) in &self.histogram {
				let freq = (count as f64).sqrt() as usize;
				let lab1 = self.get_lab(argb);
				let current_weight = if self.has_alpha() {
					let alpha = ((argb >> 24) & 0xFF) as u8;
					vec![lab1.l as f64, lab1.a as f64, lab1.b as f64, alpha as f64]
				} else {
					vec![lab1.l as f64, lab1.a as f64, lab1.b as f64]
				};
				for _ in 0..freq {
					self.std_dev_samples.push(GngNode::new(current_weight.clone()));
				}
			}
		}

		if self.m_divn < 0.04 && self.pg < 1.0 && self.pg >= COEFFICIENTS[0][1] && *n_max_colors >= 64 {
			self.enforced_dither = false;
		}
		if self.m_divn > 0.0029 && *n_max_colors <= 32 {
			self.enforced_dither = false;
		}

		let use_unique_first = (*n_max_colors < 32 && self.m_divn > 0.015 && self.m_divn < 0.032)
			|| (*n_max_colors >= 32 && *n_max_colors < 64 && self.m_divn > 0.03 && self.m_divn < 0.06);

		let epochs = self.epochs;
		if use_unique_first {
			let unique_snapshot = self.unique_samples.clone();
			self.train_batch(&unique_snapshot, epochs);
		} else {
			let samples_snapshot = self.samples.clone();
			self.train_batch(&samples_snapshot, epochs);
		}

		if self.nodes.len() > (*n_max_colors as usize) {
			eprintln!(
				"Truncated no. of clusters from {} to {}",
				self.nodes.len(),
				*n_max_colors
			);
		} else if self.nodes.len() < (*n_max_colors as usize) {
			*n_max_colors = self.nodes.len() as u32;
			eprintln!("Reduced no. of clusters to {}", *n_max_colors);
		}

		self.build_palette_from_nodes(*n_max_colors as usize)
	}

	fn nearest_color_index(&self, palette: &[ril::Rgba], n_max_colors: u32, argb: u32, _pos: i32) -> u16 {
		let mut c = BitmapUtilities::rgba_from_argb(argb);
		if c.a <= ALPHA_THRESHOLD {
			c = self.transparent_color;
		}

		let argb_c = BitmapUtilities::argb_from_rgba(&c);
		let offset = BitmapUtilities::get_argb_index(argb_c, self.has_semi_transparency, self.has_alpha());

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

			let lab2 = self.get_lab(BitmapUtilities::argb_from_rgba(&c2));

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

	pub fn closest_color_index(&self, palette: &[ril::Rgba], n_max_colors: u32, argb: u32, pos: i32) -> u16 {
		let c = BitmapUtilities::rgba_from_argb(argb);
		if c.a <= ALPHA_THRESHOLD {
			return self.nearest_color_index(palette, n_max_colors, argb, pos);
		}

		let offset = BitmapUtilities::get_argb_index(argb, self.has_semi_transparency, self.has_alpha());
		let closest = if let Some(cl) = self.closest_map.read().unwrap().get(&offset) {
			cl.clone()
		} else {
			let mut cl = vec![0u16; 4];
			cl[2] = u16::MAX;
			cl[3] = u16::MAX;

			for k in 0..n_max_colors {
				let c2 = palette[k as usize];
				let mut err = self.pr * BitmapUtilities::sqr(c2.r as f32 - c.r as f32);
				if err >= cl[3] as f32 {
					continue;
				}
				err += self.pg * BitmapUtilities::sqr(c2.g as f32 - c.g as f32);
				if err >= cl[3] as f32 {
					continue;
				}
				err += self.pb * BitmapUtilities::sqr(c2.b as f32 - c.b as f32);
				if err >= cl[3] as f32 {
					continue;
				}

				if self.has_semi_transparency {
					err += self.pa * BitmapUtilities::sqr(c2.a as f32 - c.a as f32);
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

		self.pixel_map.write().unwrap().clear();
		self.clear();

		if palette.len() > 256 {
			let mut raw_rgba = Vec::with_capacity(q_pixels.len() * 4);
			for &idx in &q_pixels {
				let p = palette.get(idx as usize).copied().unwrap_or_default();
				raw_rgba.extend_from_slice(&[p.r, p.g, p.b, p.a]);
			}

			let mut frame_bytes = Vec::new();
			let _ = crate::apng_writer::add_image(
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
				ProcessedImage::Bytes(b) => b,
				ProcessedImage::Image(img) => {
					let mut raw_rgba = Vec::with_capacity((width * height * 4) as usize);
					for row in img.pixels() {
						for px in row {
							raw_rgba.extend_from_slice(&[px.r, px.g, px.b, px.a]);
						}
					}
					let mut frame_bytes = Vec::new();
					let _ = crate::apng_writer::add_image(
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

	fn dither(
		&mut self,
		pixels: &[u32],
		palettes: &[ril::Rgba],
		width: u32,
		height: u32,
		frame_index: u32,
		dither: bool,
	) -> Box<[u16]> {
		if dither {
			let length = (width as usize) * (height as usize);
			let mut sals = vec![0.0_f32; length.max(pixels.len())];
			let saliency_base = 0.1_f32;

			for (i, &argb) in pixels.iter().enumerate() {
				let c = BitmapUtilities::rgba_from_argb(argb);
				let lab = self.get_lab(argb);
				if i < sals.len() {
					sals[i] = saliency_base
						+ (1.0 - saliency_base) * (lab.l / 100.0) * (c.a as f32 / 255.0);
				}
			}
			self.saliencies = Some(sals);
		}

		if self.enforced_dither {
			self.enforced_dither = palettes.len() < 32 || palettes.len() > 64;
		}

		let mut full_dither =
			!self.has_alpha() && palettes.len() >= 128 && self.m_divn < 0.18;
		if self.is_ga && !self.has_alpha() && palettes.len() >= 128 {
			full_dither = true;
		}
		if (palettes.len() < 32 && self.m_divn > 0.015 && self.m_divn < 0.032)
			|| (palettes.len() >= 32 && palettes.len() < 64 && self.m_divn > 0.03 && self.m_divn < 0.06)
		{
			full_dither = true;
		}

		if dither && (full_dither || !self.enforced_dither) {
			let mut q_pixels = vec![0_u16; pixels.len()];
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
			self.m_divn as f32,
			frame_index,
			dither,
			self.enforced_dither,
		);

		if !dither && palettes.len() > 32 {
			let map_len = self.pixel_map.read().unwrap().len().max(1) as f64;
			let delta = (palettes.len() as f64).powi(2) / map_len;
			let blue_weight = if delta > 0.023 {
				1.0_f32
			} else {
				(36.921 * delta + 0.906) as f32
			};
			BlueNoise::dither(
				width,
				height,
				pixels,
				palettes,
				self,
				&mut q_pixels,
				blue_weight,
			);
		}

		q_pixels
	}
}

fn learning_rate_clamp(lr: f64) -> f64 {
	lr.clamp(0.0001, 1.0)
}

impl Ditherable for DblGNGQuantizer {
	fn get_color_index(&self, argb: u32) -> u32 {
		BitmapUtilities::get_argb_index(argb, self.has_semi_transparency, self.has_alpha())
	}

	fn dither_color_index(&self, palette: &[ril::Rgba], argb: u32, index: i32) -> u16 {
		let n_max_colors = palette.len() as u32;
		if n_max_colors <= 4 {
			self.nearest_color_index(palette, n_max_colors, argb, index)
		} else {
			self.closest_color_index(palette, n_max_colors, argb, index)
		}
	}
}

impl Quantizer for DblGNGQuantizer {
	fn quantize_image(
		&mut self,
		img: &ril::Image<ril::Rgba>,
		n_max_colors: &mut u32,
		frame_index: u32,
		dither: bool,
	) -> ProcessedImage {
		let (width, height) = img.dimensions();
		let dest = ril::Image::new(width, height, ril::Rgba::transparent());

		let mut pixels = vec![0_u32; (width * height) as usize];
		let mut semi_trans_count = 0_i32;
		let mut transparent_color = ril::Rgba::transparent();
		let mut transparent_pixel_index = -1_i32;

		BitmapUtilities::grab_pixels(
			img,
			&mut pixels,
			&mut semi_trans_count,
			&mut transparent_color,
			&mut transparent_pixel_index,
			ALPHA_THRESHOLD,
		);

		self.has_semi_transparency = semi_trans_count > 0;
		self.transparent_color = transparent_color;
		self.transparent_pixel_index = transparent_pixel_index;

		if self.has_alpha() || *n_max_colors <= 32 {
			self.pr = 1.0;
			self.pg = 1.0;
			self.pb = 1.0;
			self.pa = 1.0;
		} else {
			self.pr = COEFFICIENTS[0][0];
			self.pg = COEFFICIENTS[0][1];
			self.pb = COEFFICIENTS[0][2];
		}

		let mut palette = if *n_max_colors > 2 {
			self.gngquan(&pixels, width, height, n_max_colors)
		} else {
			let mut p = vec![ril::Rgba::default(); 2];
			if self.has_alpha() {
				p[0] = self.transparent_color;
			} else {
				p[1] = ril::Rgba::new(255, 255, 255, 255);
			}
			p
		};

		if self.has_alpha() && !pixels.is_empty() && width > 0 {
			let trans_idx = self
				.transparent_pixel_index
				.clamp(0, pixels.len() as i32 - 1) as usize;
			let k = self.closest_color_index(&palette, *n_max_colors, pixels[trans_idx], trans_idx as i32) as usize;
			if *n_max_colors > 2 && k < palette.len() {
				palette[k] = self.transparent_color;
			} else if palette.len() >= 2 && palette[k.min(1)] != self.transparent_color {
				palette.swap(0, 1);
			}
		}

		let q_pixels = self.dither(&pixels, &palette, width, height, frame_index, dither);

		self.pixel_map.write().unwrap().clear();
		self.clear();

		if *n_max_colors > 256 {
			let mut q_pixels_rgba = vec![ril::Rgba::black(); q_pixels.len()];
			for (i, &idx) in q_pixels.iter().enumerate() {
				if let Some(&c) = palette.get(idx as usize) {
					q_pixels_rgba[i] = c;
				}
			}
			ProcessedImage::Image(BitmapUtilities::process_image_pixels_truecolor(
				dest,
				&q_pixels_rgba,
				self.has_semi_transparency,
			))
		} else {
			BitmapUtilities::process_image_pixels(dest, &palette, &q_pixels, self.has_alpha())
		}
	}
}