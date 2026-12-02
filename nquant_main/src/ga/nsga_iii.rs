use crate::ga::chromosome::Chromosome;
use rand::{rngs::StdRng, RngExt, SeedableRng};
use rayon::prelude::*;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::io::{self, Write};

pub struct ReferencePoint {
	pub member_size: usize,
	pub position: Vec<f32>,
	potential_members: HashMap<usize, f32>,
}

impl ReferencePoint {
	pub fn new(m: usize) -> Self {
		Self {
			member_size: 0,
			position: vec![0.0_f32; m],
			potential_members: HashMap::new(),
		}
	}

	pub fn add_member(&mut self) {
		self.member_size += 1;
	}

	pub fn add_potential_member(&mut self, member_ind: usize, distance: f32) {
		if let Some(&curr_distance) = self.potential_members.get(&member_ind) {
			if distance >= curr_distance {
				return;
			}
		}
		self.potential_members.insert(member_ind, distance);
	}

	pub fn find_closest_member(&self) -> usize {
		self.potential_members
			.iter()
			.min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal))
			.unwrap()
			.0
			.clone()
	}

	pub fn has_potential_member(&self) -> bool {
		!self.potential_members.is_empty()
	}

	pub fn random_member(&self) -> i32 {
		if self.potential_members.is_empty() {
			return -1;
		}
		let keys: Vec<usize> = self.potential_members.keys().cloned().collect();
		let idx = with_worker_rng(|rng| rng.random_range(0..keys.len()));
		keys[idx] as i32
	}

	pub fn remove_potential_member(&mut self, member_ind: usize) {
		self.potential_members.remove(&member_ind);
	}

	pub fn generate_reference_points(rps: &mut Vec<ReferencePoint>, m: usize, p: &[usize]) {
		fn generate_recursive(
			rps: &mut Vec<ReferencePoint>,
			pt: &ReferencePoint,
			num_objs: usize,
			left: usize,
			total: usize,
			element: usize,
		) {
			if element == num_objs - 1 {
				let mut new_pt = ReferencePoint {
					member_size: pt.member_size,
					position: pt.position.clone(),
					potential_members: HashMap::new(),
				};
				new_pt.position[element] = left as f32 / total as f32;
				rps.push(new_pt);
			} else {
				for i in 0..=left {
					let mut new_pt = ReferencePoint {
						member_size: pt.member_size,
						position: pt.position.clone(),
						potential_members: HashMap::new(),
					};
					new_pt.position[element] = i as f32 / total as f32;
					generate_recursive(rps, &new_pt, num_objs, left - i, total, element + 1);
				}
			}
		}

		let pt = ReferencePoint::new(m);
		generate_recursive(rps, &pt, m, p[0], p[0], 0);

		if p.len() > 1 {
			let mut inside_rps = Vec::new();
			generate_recursive(&mut inside_rps, &pt, m, p[1], p[1], 0);

			let center = 1.0_f32 / m as f32;
			for mut inside_rp in inside_rps {
				for j in 0..inside_rp.position.len() {
					inside_rp.position[j] = center + inside_rp.position[j] / 2.0_f32;
				}
				rps.push(inside_rp);
			}
		}
	}
}

pub struct NsgaIII<T: Chromosome<T> + Clone> {
	pub best: Option<T>,
	pub prototype: T,
	pub population_size: usize,
	pub number_of_crossover_points: usize,
	pub mutation_size: usize,
	pub crossover_probability: f32,
	pub mutation_probability: f32,
	pub repeat_ratio: f32,
	criteria_length: usize,
	obj_division: Vec<usize>,
}

thread_local! {
	static WORKER_RNG: RefCell<Option<StdRng>> = const { RefCell::new(None) };
}

pub(crate) fn seed_worker_threads(base_seed: u64) {
	let worker_count = rayon::current_num_threads().max(1);
	(0..worker_count).into_par_iter().for_each(|worker_idx| {
		let worker_seed = base_seed
			.wrapping_add(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(worker_idx as u64 + 1));
		WORKER_RNG.with(|cell| {
			*cell.borrow_mut() = Some(StdRng::seed_from_u64(worker_seed));
		});
	});
}

pub(crate) fn with_worker_rng<F, R>(f: F) -> R
where
	F: FnOnce(&mut StdRng) -> R,
{
	WORKER_RNG.with(|cell| {
		let mut opt = cell.borrow_mut();
		let rng = opt.get_or_insert_with(|| StdRng::seed_from_u64(0));
		f(rng)
	})
}

impl<T: Chromosome<T> + Clone> NsgaIII<T> {
	pub fn new(
		prototype: T,
		number_of_crossover_points: usize,
		mutation_size: usize,
		crossover_probability: f32,
		mutation_probability: f32,
	) -> Self {
		let criteria_length = prototype.objectives().len();
		let mut obj_division = Vec::new();
		if criteria_length < 8 {
			obj_division.push(6);
		} else {
			obj_division.push(3);
			obj_division.push(2);
		}

		let initial_best = Some(prototype.make_new_from_prototype());

		Self {
			best: initial_best,
			prototype,
			population_size: 9,
			number_of_crossover_points,
			mutation_size,
			crossover_probability,
			mutation_probability,
			repeat_ratio: 0.0_f32,
			criteria_length,
			obj_division,
		}
	}

	pub fn result(&self) -> T {
		self.best.clone().unwrap()
	}

	pub fn set_best(&mut self, best: T) {
		self.best = Some(best);
	}

	pub fn update_best_from_candidates<'a, I>(&mut self, candidates: I)
	where
		T: 'a,
		I: IntoIterator<Item = &'a T>,
	{
		let mut current_best = self.result();
		for candidate in candidates {
			let better_fitness = candidate.fitness() > current_best.fitness();
			let dominates_current = candidate.dominates(&current_best) && !current_best.dominates(candidate);
			if better_fitness || dominates_current {
				current_best = candidate.clone();
			}
		}
		self.set_best(current_best);
	}

	pub fn prototype(&self) -> Option<&T> {
		Some(&self.prototype)
	}

	pub fn population_size(&self) -> usize {
		self.population_size
	}

	pub fn set_population_size(&mut self, number_of_chromosomes: usize) {
		self.population_size = number_of_chromosomes.max(2);
	}

	pub fn mutation_size(&self) -> usize {
		self.mutation_size
	}

	pub fn mutation_probability(&self) -> f32 {
		self.mutation_probability
	}

	pub fn set_repeat_ratio(&mut self, ratio: f32) {
		self.repeat_ratio = ratio;
	}

	fn perpendicular_distance(direction: &[f32], point: &[f32]) -> f32 {
		let mut numerator = 0.0_f32;
		let mut denominator = 0.0_f32;
		for i in 0..direction.len() {
			numerator += direction[i] * point[i];
			denominator += direction[i].powi(2);
		}

		if denominator <= 0.0_f32 {
			return f32::MAX;
		}

		let k = numerator / denominator;
		let mut d = 0.0_f32;
		for i in 0..direction.len() {
			d += (k * direction[i] - point[i]).powi(2);
		}

		d.sqrt()
	}

	fn associate(rps: &mut [ReferencePoint], pop: &[T], fronts: &[Vec<usize>]) {
		for (t, front) in fronts.iter().enumerate() {
			for &member_ind in front {
				let mut min_rp = rps.len() - 1;
				let mut min_dist = f32::MAX;
				for (r, rp) in rps.iter().enumerate() {
					let d = Self::perpendicular_distance(&rp.position, pop[member_ind].converted_objectives());
					if d < min_dist {
						min_dist = d;
						min_rp = r;
					}
				}

				if t + 1 != fronts.len() {
					rps[min_rp].add_member();
				} else {
					rps[min_rp].add_potential_member(member_ind, min_dist);
				}
			}
		}
	}

	fn gaussian_elimination(a: &mut [Vec<f32>], b: &[f32]) -> Vec<f32> {
		let n = a.len();
		for i in 0..n {
			a[i].push(b[i]);
		}

		for base in 0..n - 1 {
			for target in base + 1..n {
				let ratio = a[target][base] / a[base][base];
				let base_row = a[base].clone();
				for term in 0..a[base].len() {
					a[target][term] -= base_row[term] * ratio;
				}
			}
		}

		let mut x = vec![0.0_f32; n];
		for i in (0..n).rev() {
			for known in i + 1..n {
				a[i][n] -= a[i][known] * x[known];
			}
			x[i] = a[i][n] / a[i][i];
		}
		x
	}

	fn asf(objs: &[f32], weight: &[f32]) -> f32 {
		let mut max_ratio = f32::MIN;
		for f in 0..objs.len() {
			let w = weight[f].max(1e-6_f32);
			max_ratio = max_ratio.max(objs[f] / w);
		}
		max_ratio
	}

	fn find_extreme_points(pop: &[T], fronts: &[Vec<usize>]) -> Vec<usize> {
		let num_obj = pop[0].objectives().len();
		let mut exp = Vec::new();

		for f in 0..num_obj {
			let mut w = vec![1e-6_f32; num_obj];
			w[f] = 1.0_f32;

			let mut min_asf = f32::MAX;
			let mut min_indv = fronts[0][0];

			for &front_indv in &fronts[0] {
				let asf = Self::asf(pop[front_indv].converted_objectives(), &w);
				if asf < min_asf {
					min_asf = asf;
					min_indv = front_indv;
				}
			}
			exp.push(min_indv);
		}
		exp
	}

	fn find_max_objectives(pop: &[T]) -> Vec<f32> {
		let num_obj = pop[0].objectives().len();
		let mut max_point = vec![f32::MIN; num_obj];
		for ind in pop {
			let objs = ind.objectives();
			for f in 0..max_point.len() {
				max_point[f] = max_point[f].max(objs[f]);
			}
		}
		max_point
	}

	fn find_niche_reference_point(rps: &[ReferencePoint]) -> usize {
		let mut min_size = usize::MAX;
		for rp in rps {
			min_size = min_size.min(rp.member_size);
		}

		let mut min_rps = Vec::new();
		for (r, rp) in rps.iter().enumerate() {
			if rp.member_size == min_size {
				min_rps.push(r);
			}
		}

		let idx = with_worker_rng(|rng| rng.random_range(0..min_rps.len()));
		min_rps[idx]
	}

	fn construct_hyperplane(&self, pop: &[T], extreme_points: &[usize]) -> Vec<f32> {
		let num_obj = pop[0].objectives().len();
		let mut duplicate = false;
		for i in 0..extreme_points.len() {
			for j in i + 1..extreme_points.len() {
				if extreme_points[i] == extreme_points[j] {
					duplicate = true;
					break;
				}
			}
			if duplicate {
				break;
			}
		}

		let mut intercepts = Vec::new();
		let mut negative_intercept = false;

		if !duplicate {
			let b = vec![1.0_f32; num_obj];
			let mut a = vec![Vec::new(); extreme_points.len()];
			for p in 0..extreme_points.len() {
				a[p] = pop[extreme_points[p]].converted_objectives().to_vec();
			}

			let x = Self::gaussian_elimination(&mut a, &b);
			for f in 0..num_obj {
				intercepts.push(1.0_f32 / x[f]);
				if x[f] < 0.0_f32 {
					negative_intercept = true;
					break;
				}
			}
		}

		if duplicate || negative_intercept {
			intercepts = Self::find_max_objectives(pop);
		}

		intercepts
	}

	fn normalize_objectives(pop: &mut [T], fronts: &[Vec<usize>], intercepts: &[f32], ideal_point: &[f32]) {
		for front in fronts {
			for &ind in front {
				let conv_objs = pop[ind].converted_objectives_mut();
				for f in 0..conv_objs.len() {
					if (intercepts[f] - ideal_point[f]).abs() > 1e-10_f32 {
						conv_objs[f] /= intercepts[f] - ideal_point[f];
					} else {
						conv_objs[f] /= 1e-10_f32;
					}
				}
			}
		}
	}

	pub fn nondominated_sort(&self, pop: &[T]) -> Vec<Vec<usize>> {
		let mut fronts = Vec::new();
		let mut num_assigned_individuals = 0;
		let mut rank = 1;
		let mut indv_ranks = vec![0; pop.len()];

		while num_assigned_individuals < pop.len() {
			let mut cur_front = Vec::new();

			for i in 0..pop.len() {
				if indv_ranks[i] > 0 {
					continue;
				}

				let mut be_dominated = false;
				let mut j = 0;
				while j < cur_front.len() {
					if Chromosome::dominates(&pop[cur_front[j]], &pop[i]) {
						be_dominated = true;
						break;
					} else if pop[i].dominates(&pop[cur_front[j]]) {
						cur_front.remove(j);
					} else {
						j += 1;
					}
				}

				if !be_dominated {
					cur_front.push(i);
				}
			}

			for &front in &cur_front {
				indv_ranks[front] = rank;
			}

			num_assigned_individuals += cur_front.len();
			fronts.push(cur_front);
			rank += 1;
		}

		fronts
	}

	fn select_cluster_member(rp: &ReferencePoint) -> i32 {
		if rp.has_potential_member() {
			if rp.member_size == 0 {
				return rp.find_closest_member() as i32;
			}
			return rp.random_member();
		}
		-1
	}

	fn translate_objectives(pop: &mut [T], fronts: &[Vec<usize>]) -> Vec<f32> {
		let mut ideal_point = Vec::new();
		let num_obj = pop[0].objectives().len();
		for f in 0..num_obj {
			let mut minf = f32::MAX;
			for &front_indv in &fronts[0] {
				minf = minf.min(pop[front_indv].objectives()[f]);
			}
			ideal_point.push(minf);

			for front in fronts {
				for &ind in front {
					let obj_val = pop[ind].objectives()[f];
					pop[ind].resize_converted_objectives(num_obj);
					let converted_objectives = pop[ind].converted_objectives_mut();
					converted_objectives[f] = obj_val - minf;
				}
			}
		}
		ideal_point
	}

	pub fn replacement(&self, population: &mut Vec<T>) -> Vec<T> {
		let mut rps = Vec::new();
		ReferencePoint::generate_reference_points(&mut rps, self.criteria_length, &self.obj_division);
		self.selection(population, &mut rps)
	}

	fn selection(&self, cur: &mut [T], rps: &mut Vec<ReferencePoint>) -> Vec<T> {
		let mut next = Vec::new();
		let fronts = self.nondominated_sort(cur);

		let mut last = 0;
		let mut next_size = 0;
		while next_size < self.population_size {
			next_size += fronts[last].len();
			last += 1;
		}

		let truncated_fronts = fronts[0..last].to_vec();

		for t in 0..truncated_fronts.len() - 1 {
			for &front_indv in &truncated_fronts[t] {
				next.push(cur[front_indv].clone());
			}
		}

		if next.len() == self.population_size {
			return next;
		}

		let ideal_point = Self::translate_objectives(cur, &truncated_fronts);
		let extreme_points = Self::find_extreme_points(cur, &truncated_fronts);
		let intercepts = self.construct_hyperplane(cur, &extreme_points);
		Self::normalize_objectives(cur, &truncated_fronts, &intercepts, &ideal_point);

		Self::associate(rps, cur, &truncated_fronts);

		while next.len() < self.population_size {
			let min_rp = Self::find_niche_reference_point(rps);
			let chosen = Self::select_cluster_member(&rps[min_rp]);
			if chosen < 0 {
				rps.remove(min_rp);
			} else {
				rps[min_rp].add_member();
				rps[min_rp].remove_potential_member(chosen as usize);
				next.push(cur[chosen as usize].clone());
			}
		}

		next
	}

	pub fn crossing(&self, population: &[T]) -> Vec<T>
	where
		T: Send + Sync,
	{
		let population_size = population.len();
		let num_points = self.number_of_crossover_points;
		let crossover_prob = self.crossover_probability;

		(0..population_size)
			.into_par_iter()
			.step_by(2)
			.flat_map_iter(|i| {
				let (father, mother) = with_worker_rng(|rng| {
					(
						rng.random_range(0..population_size),
						rng.random_range(0..population_size),
					)
				});

				let child1 = with_worker_rng(|rng| {
					population[father].crossover(
						&population[mother],
						num_points,
						crossover_prob,
						rng,
					)
				});

				let child2 = (i + 1 < population_size).then(|| {
					with_worker_rng(|rng| {
						population[mother].crossover(
							&population[father],
							num_points,
							crossover_prob,
							rng,
						)
					})
				});

				std::iter::once(child1).chain(child2)
			})
			.collect()
	}

	pub fn initialize(&self) -> Vec<T>
	where
		T: Send + Sync,
	{
		if self.population_size == 0 {
			return Vec::new();
		}

		let mut result = Vec::with_capacity(self.population_size);
		result.push(self.prototype.make_new_from_prototype());

		result.par_extend(
			(1..self.population_size)
				.into_par_iter()
				.map(|_| self.prototype.make_new_from_prototype()),
		);

		result
	}

	pub fn reform(&mut self) {
		if self.crossover_probability < 95.0_f32 {
			self.crossover_probability += 1.0_f32;
		} else if self.mutation_probability < 30.0_f32 {
			self.mutation_probability += 1.0_f32;
		}
	}

	pub fn run(&mut self, max_repeat: usize, min_fitness: f32)
	where
		T: Send + Sync,
	{
		if self.prototype().is_none() {
			return;
		}

		let seed = (self.population_size as u64)
			.wrapping_mul(31)
			.wrapping_add(self.criteria_length as u64);
		seed_worker_threads(seed);

		let mut pop = [self.initialize(), Vec::new()];
		self.update_best_from_candidates(pop[0].iter());

		let mut current_generation: usize = 0;
		let mut best_not_enhance: usize = 0;
		let mut last_best_fit: f32 = self.result().fitness();

		let mut cur: usize = 0;
		let mut next: usize = 1;

		loop {
			if current_generation > 0 {
				let best_fit = self.result().fitness();
				print!("\r\x1b[KFitness: {:>10.4} \t Generation: {}", best_fit, current_generation);
				io::stdout().flush().unwrap();

				if best_fit > min_fitness {
					break;
				}

				let difference = (best_fit - last_best_fit).abs();
				if difference <= 1e-6_f32 {
					best_not_enhance += 1;
				} else {
					last_best_fit = best_fit;
					best_not_enhance = 0;
				}

				if best_not_enhance >= max_repeat {
					break;
				}

				if best_not_enhance > (max_repeat / 50).max(1) {
					self.reform();
				}
			}

			// Crossover
			let mut offspring = self.crossing(&pop[cur]);

			// Mutation
			let mutation_size = self.mutation_size;
			let mutation_prob = self.mutation_probability;
			offspring.par_iter_mut().for_each(|child| {
				with_worker_rng(|rng| {
					child.mutation(mutation_size, mutation_prob, rng);
				});
			});

			pop[cur].extend(offspring);

			// Replacement
			pop[next] = self.replacement(&mut pop[cur]);
			self.update_best_from_candidates(pop[next].iter().chain(pop[cur].iter()));

			std::mem::swap(&mut cur, &mut next);
			current_generation += 1;
		}
	}
}