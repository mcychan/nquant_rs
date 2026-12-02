use crate::ga::chromosome::Chromosome;
use crate::ga::nsga_iii::{seed_worker_threads, with_worker_rng, NsgaIII};
use rayon::prelude::*;
use std::io::{self, Write};

pub struct ApNsgaIII<T: Chromosome<T> + Clone> {
	base: NsgaIII<T>,
	max_iterations: usize,
	max_repeat: usize,
	worst: Option<T>,
}

impl<T: Chromosome<T> + Clone> ApNsgaIII<T> {
	pub fn new(
		prototype: T,
		number_of_crossover_points: usize,
		mutation_size: usize,
		crossover_probability: f32,
		mutation_probability: f32,
	) -> Self {
		let max_iterations = 5;
		let max_repeat = std::cmp::min(15, max_iterations / 2);
		Self {
			base: NsgaIII::new(
				prototype,
				number_of_crossover_points,
				mutation_size,
				crossover_probability,
				mutation_probability,
			),
			max_iterations,
			max_repeat,
			worst: None,
		}
	}

	pub fn result(&self) -> T {
		self.base.result()
	}

	fn ex(&self, chromosome: &T) -> f32 {
		let mut numerator = 0.0_f32;
		let mut denominator = 0.0_f32;
		let best = self.result();
		let worst = self.worst.as_ref().unwrap();

		let chrom_objs = chromosome.objectives();
		let best_objs = best.objectives();
		let worst_objs = worst.objectives();

		for f in 0..chrom_objs.len() {
			numerator += chrom_objs[f] - best_objs[f];
			denominator += worst_objs[f] - best_objs[f];
		}

		let mut denom = denominator + 1.0_f32;
		if !denom.is_finite() || denom == 0.0_f32 {
			denom = 0.000001_f32;
		}
		(numerator + 1.0_f32) / denom
	}

	fn pop_dec(&self, population: &mut Vec<T>) {
		let mut n = population.len();
		if n <= self.base.population_size() {
			return;
		}

		let rank = (0.3_f32 * self.base.population_size() as f32) as usize;

		let mut i = 0;
		while i < n {
			let ex_value = self.ex(&population[i]);

			if ex_value > 0.5_f32 && i > rank {
				population.remove(i);
				n -= 1;
				if n <= self.base.population_size() {
					break;
				}
			} else {
				i += 1;
			}
		}
	}

	fn dual_ctrl_strategy(&mut self, population: &mut Vec<T>, best_not_enhance: usize, n_max: usize) {
		let mut n = population.len();
		let n_tmp = n;

		for i in 0..n_tmp {
			let chromosome = population[i].clone();
			let mut tumor = chromosome.make_new_from_prototype();

			with_worker_rng(|rng| {
				tumor.mutation(self.base.mutation_size(), self.base.mutation_probability(), rng);
			});

			self.worst = Some(population[population.len() - 1].clone());
			let best = self.result();

			let dominates_best = <T as Chromosome<T>>::dominates(&tumor, &best);
			let higher_fitness_than_best = tumor.fitness() > best.fitness();

			if <T as Chromosome<T>>::dominates(&tumor, &chromosome) {
				population[i] = tumor.clone();
				if dominates_best || higher_fitness_than_best {
					self.base.set_best(tumor);
				}
			} else if higher_fitness_than_best {
				self.base.set_best(tumor.clone());
			} else if best_not_enhance >= self.max_repeat && n < n_max {
				n += 1;
				let worst_ref = self.worst.as_ref().unwrap();
				if <T as Chromosome<T>>::dominates(worst_ref, &tumor) {
					population.push(tumor.clone());
					self.worst = Some(tumor);
				} else {
					let insert_idx = population.len().saturating_sub(1);
					population.insert(insert_idx, tumor);
				}
			}
		}
		self.pop_dec(population);
	}

	pub fn replacement(&self, population: &mut Vec<T>) -> Vec<T> {
		let mut replaced = self.base.replacement(population);
		replaced.sort_by(|a, b| b.fitness().partial_cmp(&a.fitness()).unwrap_or(std::cmp::Ordering::Equal));
		replaced
	}

	pub fn run(&mut self, max_repeat: usize, min_fitness: f32)
	where
		T: Send + Sync,
	{
		if self.base.prototype().is_none() {
			return;
		}

		let criteria_len = self.base.result().objectives().len();
		let seed = (self.base.population_size() as u64)
			.wrapping_mul(31)
			.wrapping_add(criteria_len as u64);
		seed_worker_threads(seed);

		let mut pop = [self.base.initialize(), Vec::new()];
		self.base.update_best_from_candidates(pop[0].iter());

		let n_max = (1.5_f32 * self.base.population_size() as f32) as usize;

		let mut current_generation = 0;
		let mut best_not_enhance = 0;
		let mut last_best_fit = self.base.result().fitness();

		let mut cur = 0;
		let mut next = 1;

		while current_generation < self.max_iterations {
			if current_generation > 0 {
				let best_fit = self.base.result().fitness();

				let difference = (best_fit - last_best_fit).abs();
				if difference <= 1e-6_f32 {
					best_not_enhance += 1;
				} else {
					last_best_fit = best_fit;
					best_not_enhance = 0;
				}

				let suffix = if best_not_enhance >= self.max_repeat {
					" ..."
				} else {
					"    " // spaces keep width consistent when clearing
				};

				print!(
					"\r\x1b[KFitness: {:>10.4} \t Generation: {}{}",
					best_fit,
					current_generation,
					suffix
				);
				io::stdout().flush().unwrap();

				if best_fit > min_fitness {
					break;
				}

				if best_not_enhance > (max_repeat / 50).max(1) {
					self.base.reform();
				}
			}

			/******************* crossover *****************/
			let mut offspring = self.base.crossing(&pop[cur]);

			/******************* mutation *****************/
			let mutation_size = self.base.mutation_size();
			let mutation_prob = self.base.mutation_probability();

			offspring.par_iter_mut().for_each(|child| {
				with_worker_rng(|rng| {
					child.mutation(mutation_size, mutation_prob, rng);
				});
			});

			pop[cur].extend(offspring);

			pop[next] = self.replacement(&mut pop[cur]);
			self.base.update_best_from_candidates(pop[next].iter().chain(pop[cur].iter()));

			self.dual_ctrl_setup(pop[next].clone());
			self.dual_ctrl_strategy(&mut pop[next], best_not_enhance, n_max);

			std::mem::swap(&mut cur, &mut next);
			current_generation += 1;
		}
	}

	fn dual_ctrl_setup(&mut self, population: Vec<T>) {
		if !population.is_empty() {
			self.worst = Some(population[population.len() - 1].clone());
		}
	}
}