pub trait Chromosome<T>: Sized {
	fn make_new_from_prototype(&self) -> T;
	fn fitness(&self) -> f32;
	fn crossover(&self, mother: &T, number_of_crossover_points: usize, crossover_probability: f32) -> T;
	fn mutation(&mut self, mutation_size: usize, mutation_probability: f32);
	fn objectives(&self) -> &[f32];
	fn converted_objectives(&self) -> &[f32];
	fn converted_objectives_mut(&mut self) -> &mut [f32];
	fn resize_converted_objectives(&mut self, num_obj: usize);
	fn dominates(&self, other: &T) -> bool;
}