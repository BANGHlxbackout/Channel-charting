import gc
import os
import tempfile
import matplotlib.pyplot as plt
import multiprocessing as mp
import scipy.sparse.csgraph
from tqdm.auto import tqdm
import sklearn.neighbors
import tensorflow as tf
import scipy.special
import numpy as np
import threading
import sklearn
import keras
import queue

from DissimilarityMetrics import resolve_memory_profile

def find_shortest_paths(pairwise_dissimilarity_matrix, target_nodes = None, n_neighbors = 20, max_processes = 10):
    nbrs_alg = sklearn.neighbors.NearestNeighbors(n_neighbors = n_neighbors, metric="precomputed", n_jobs = -1)
    nbrs = nbrs_alg.fit(pairwise_dissimilarity_matrix)
    nbg = sklearn.neighbors.kneighbors_graph(nbrs, n_neighbors, metric = "precomputed", mode="distance")

    if target_nodes is None:
        target_nodes = np.arange(nbg.shape[0], dtype = np.int32)

    geodesic_predecessor_matrix = np.zeros((target_nodes.shape[0], nbg.shape[1]), dtype = np.int32)

    def shortest_path_worker(todo_queue, output_queue):
        while True:
            index = todo_queue.get()
    
            if index == -1:
                output_queue.put((-1, None))
                break
    
            d, predecessors = scipy.sparse.csgraph.dijkstra(nbg, directed=False, indices=target_nodes[index], return_predecessors=True)
            predecessors[predecessors == -9999] = -1
            del d
                
            output_queue.put((index, predecessors))
    
    with tqdm(total = len(target_nodes) * nbg.shape[0], desc="Computing Shortest Paths") as pbar:
        todo_queue = queue.Queue()
        output_queue = queue.Queue()

        for i in tqdm(range(len(target_nodes)), desc="Preparing Dijkstra Inputs"):
            todo_queue.put(i)

        process_count = min(max_processes, mp.cpu_count())

        for i in tqdm(range(process_count), desc="Starting Threads"):
            todo_queue.put(-1)
            t = threading.Thread(target = shortest_path_worker, args = (todo_queue, output_queue))
            t.start()

        finished_processes = 0
        while finished_processes != process_count:
            i, p = output_queue.get()

            if i == -1:
                finished_processes = finished_processes + 1
            else:
                geodesic_predecessor_matrix[i,:] = p
                pbar.update(len(p))

    del nbg
    del nbrs
    del nbrs_alg
    
    return geodesic_predecessor_matrix

def find_path_with_most_hops(predecessor_matrix):
    def path_hops_worker(todo_queue, output_queue):
        while True:
            i = todo_queue.get()
    
            if i is None:
                output_queue.put(None)
                break
    
            hops = 0
            current = np.arange(predecessor_matrix.shape[1], dtype = np.int32)
            active = (current != -1)
            while np.any(active):
                current[active] = predecessor_matrix[i, current[active]]
                active = (current != -1)
                hops = hops + 1
                
            output_queue.put(hops)

    most_hops = 0
    with tqdm(total = predecessor_matrix.shape[0], desc="Computing longest paths") as pbar:
        todo_queue = queue.Queue()
        output_queue = queue.Queue()

        for i in tqdm(range(predecessor_matrix.shape[0]), desc="Preparing tasks"):
            todo_queue.put(i)

        for i in tqdm(range(mp.cpu_count()), desc="Starting threads"):
            todo_queue.put(None)
            t = threading.Thread(target = path_hops_worker, args = (todo_queue, output_queue))
            t.start()

        finished_processes = 0
        while finished_processes != mp.cpu_count():
            hops = output_queue.get()

            if hops is None:
                finished_processes = finished_processes + 1
            else:
                if hops > most_hops:
                    most_hops = hops
                pbar.update(1)

    return most_hops

def contract_path(predecessors, dissimilarity_choices, metric_to_contract, chunk_rows=1024):
    total_rows = predecessors.shape[0]
    while True:
        total_contracted = 0
        for r0 in range(0, total_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, total_rows)
            pred_chunk = np.asarray(predecessors[r0:r1])
            choice_chunk = np.asarray(dissimilarity_choices[r0:r1])
            predecessors_choice = np.take_along_axis(choice_chunk, pred_chunk, 1)
            predecessors_of_predecessors = np.take_along_axis(pred_chunk, pred_chunk, 1)

            contractable = (
                (choice_chunk == metric_to_contract)
                & (predecessors_choice == metric_to_contract)
                & (pred_chunk != -1)
                & (predecessors_of_predecessors != -1)
            )
            count = int(contractable.sum())
            if count > 0:
                pred_chunk[contractable] = predecessors_of_predecessors[contractable]
                predecessors[r0:r1] = pred_chunk
                total_contracted += count

        print(f"{total_contracted} path sections remain to be contracted")
        if total_contracted == 0:
            break
    if hasattr(predecessors, "flush"):
        predecessors.flush()
    
class GaussianDissimilarityModel:
    def __init__(self, metrics, enable_path_contraction = True, memory_mode = "auto"):
        self.metrics = metrics
        self.memory_mode = memory_mode
        self._tmpdir = None

        self.datapoint_count = metrics[0].get_datapoint_count()
        for metric in metrics[1:]:
            assert(metric.get_datapoint_count() == self.datapoint_count)

        self.enable_path_contraction = enable_path_contraction

    def generate_short_paths(self, total_path_count = 40000, realization_count = 8, variance_scale = 0.1):
        assert(total_path_count % realization_count == 0)
        paths_per_realization = total_path_count // realization_count
        profile = resolve_memory_profile(
            self.memory_mode,
            datapoint_count=self.datapoint_count,
            total_path_count=total_path_count,
        )
        work_dtype = profile["matrix_dtype"]
        print(
            f"[memory] GaussianDissimilarityModel: mode={profile['resolved_mode']} "
            f"(requested={profile['requested_mode']}, avail_ram={profile['available_ram_gb']} GiB, "
            f"est_full={profile['estimated_full_ram_gb']} GiB, dtype={np.dtype(work_dtype).name}, "
            f"memmap={profile['use_memmap']})",
            flush=True,
        )

        self.target_nodes = np.random.randint(self.datapoint_count, size = total_path_count)
        if profile["use_memmap"]:
            if self._tmpdir is not None:
                self._tmpdir.cleanup()
            self._tmpdir = tempfile.TemporaryDirectory(prefix="gdm_")
            self.predecessor_matrix = np.memmap(
                os.path.join(self._tmpdir.name, "predecessor_matrix.dat"),
                dtype=np.int32,
                mode="w+",
                shape=(total_path_count, self.datapoint_count),
            )
            self.dissimilarity_matrix_choices = np.memmap(
                os.path.join(self._tmpdir.name, "dissim_choices.dat"),
                dtype=np.int8,
                mode="w+",
                shape=(total_path_count, self.datapoint_count),
            )
        else:
            self._tmpdir = None
            self.predecessor_matrix = np.zeros((total_path_count, self.datapoint_count), dtype = np.int32)
            self.dissimilarity_matrix_choices = np.zeros((total_path_count, self.datapoint_count), dtype = np.int8)

        n = self.datapoint_count
        col_arange = np.arange(n)[np.newaxis, :]
        block_size = 1024

        # Does not return anything, but does the processing...
        # Rounds determines how many times realizations should be drawn randomly
        for realization_index in tqdm(range(realization_count)):
            first_path_index = realization_index * paths_per_realization
            last_path_index = (realization_index + 1) * paths_per_realization

            print("Generating dissimilarity realizations...")
            # Allocate one work matrix in RAM for fast nearest-neighbor graph construction,
            # and stream pairwise min/argmin across metrics instead of holding (N, N, M) in RAM.
            pairwise_dissimilarity_matrix = np.empty((n, n), dtype = work_dtype)
            self.metrics[0].get_realization(pairwise_dissimilarity_matrix, variance_scale)

            choice_path = None
            scratch_path = None
            if len(self.metrics) == 1:
                dissimilarity_matrix_choice = None
            else:
                if profile["use_memmap"]:
                    choice_path = os.path.join(self._tmpdir.name, f"choice_r{realization_index}.dat")
                    scratch_path = os.path.join(self._tmpdir.name, f"scratch_r{realization_index}.dat")
                    dissimilarity_matrix_choice = np.memmap(choice_path, dtype=np.int8, mode="w+", shape=(n, n))
                    scratch = np.memmap(scratch_path, dtype=work_dtype, mode="w+", shape=(n, n))
                else:
                    dissimilarity_matrix_choice = np.zeros((n, n), dtype=np.int8)
                    scratch = np.empty((n, n), dtype=work_dtype)

                dissimilarity_matrix_choice.fill(0)
                print("Choosing smallest dissimilarity realization pair-wise...")
                for i, metric in enumerate(tqdm(self.metrics[1:]), start=1):
                    metric.get_realization(scratch, variance_scale)
                    for start in range(0, n, block_size):
                        stop = min(start + block_size, n)
                        p_blk = pairwise_dissimilarity_matrix[start:stop]
                        s_blk = scratch[start:stop]
                        better = s_blk < p_blk
                        if np.any(better):
                            p_blk[better] = s_blk[better]
                            c_blk = dissimilarity_matrix_choice[start:stop]
                            c_blk[better] = i
                if hasattr(dissimilarity_matrix_choice, "flush"):
                    dissimilarity_matrix_choice.flush()
                del scratch
                if scratch_path and os.path.exists(scratch_path):
                    os.remove(scratch_path)

            # Run shortest path algorithm
            # dissimilarity_matrix_choices stores which type of dissimilarity (velocity model, adp model, ...) was used to go from datapoint x along
            # the path towards the target datapoint to the next hop.
            # It has shape (total_path_count, self.datapoint_count), so the first axis determines the path we are on (and hence also the target datapoint) and the
            # second axis determines the datapoint (node) from which the current hop starts.
            print("Running shortest path algorithm...")
            current_target_nodes = self.target_nodes[first_path_index:last_path_index]
            predecessors = find_shortest_paths(pairwise_dissimilarity_matrix, current_target_nodes)
            del pairwise_dissimilarity_matrix

            assert(np.all(np.sum(predecessors == -1, axis = 1) == 1))

            self.predecessor_matrix[first_path_index:last_path_index] = predecessors
            if dissimilarity_matrix_choice is None:
                self.dissimilarity_matrix_choices[first_path_index:last_path_index] = 0
            else:
                chunk_rows = 512
                for r0 in range(0, predecessors.shape[0], chunk_rows):
                    r1 = min(r0 + chunk_rows, predecessors.shape[0])
                    self.dissimilarity_matrix_choices[first_path_index + r0 : first_path_index + r1] = (
                        dissimilarity_matrix_choice[col_arange, predecessors[r0:r1]]
                    )
                del dissimilarity_matrix_choice
                if choice_path and os.path.exists(choice_path):
                    os.remove(choice_path)

            del predecessors
            if hasattr(self.predecessor_matrix, "flush"):
                self.predecessor_matrix.flush()
                self.dissimilarity_matrix_choices.flush()
            gc.collect()

        # Optional step for faster training: Contract predecessor matrix
        # Some dissimilarity metrics may be "contractable", which means that path A->B->C and path A->C have the same
        # mean, variance dissimilarity if all hops "->" refer to the same dissimilarity.
        # In that case, we can shorten the path by replacing the predecessor of C (which is B) with A.
        # We can detect this from the predecessor matrix by checking if an entry has the same dissimilarity type as its predecessor.
        # This algorithm has log(N) complexity, where N is the length of the longest path for the same dissimilarity type.
        if self.enable_path_contraction:
            for metric_type, metric in enumerate(self.metrics):
                if metric.is_contractable():
                    print(f"Contracting paths for metric {metric.__class__.__name__}")
                    contract_path(self.predecessor_matrix, self.dissimilarity_matrix_choices, metric_type)

        # Determine new longest path after contraction
        print("Determining longest short path...")
        self.longest_shortest_path = find_path_with_most_hops(self.predecessor_matrix)
        print(f"Longest short path has {self.longest_shortest_path} hops")

    def get_longest_shortest_path(self):
        return self.longest_shortest_path
    
    def get_random_short_paths(self, path_count, hop_skip_limit = None):
        # returns (path_targets, path_sources, paths, path_hops, path_means, path_variances)
        # where paths is of shape (path_count, maximum path length) and all others are of shape path_count

        # Target and source indices to cached predecessor matrix
        # Source indices are also datapoint indices, but target indices must be translated to datapoint indices
        # using self.target_nodes[path_target_indices]
        path_target_indices = np.random.randint(self.predecessor_matrix.shape[0], size = path_count)
        path_source_indices = np.random.randint(self.predecessor_matrix.shape[1], size = path_count)

        # Prevent pairs where both indices refer to the same datapoint
        path_source_indices[path_source_indices == self.target_nodes[path_target_indices]] = (path_source_indices[path_source_indices == self.target_nodes[path_target_indices]] + 1) % self.predecessor_matrix.shape[1]
        
        current = np.copy(path_source_indices)
        paths = np.zeros((len(current), self.longest_shortest_path + 1), dtype = np.int32)
        path_hops = np.zeros(len(current), dtype = np.int32)

        for i in range(self.longest_shortest_path):
            paths[:, i] = current
            previous = current
            active = (current != self.target_nodes[path_target_indices])

            current[active] = self.predecessor_matrix[path_target_indices[active], current[active]]
            path_hops[np.logical_and(active, current == self.target_nodes[path_target_indices])] = i + 1

        paths[:, self.longest_shortest_path] = current

        # Compute mean total dissimilarity as well as uncertainty about it (variance) along paths
        # Use provided models to compute means / variances for individual dissimilarity types
        # Assume that dissimilarity models are independent, i.e., variances are just added up
        dissim_choice = np.take_along_axis(self.dissimilarity_matrix_choices[path_target_indices], paths[:,:-1], 1)
        
        # Assume that p(d) from different models are entirely uncorrelated
        total_dissimilarity_means = np.zeros(len(paths), dtype=np.float64)
        total_dissimilarity_variances = np.zeros(len(paths), dtype=np.float64)

        for metric_type, metric in enumerate(self.metrics):
            means, variances = metric.mean_variance_along_path(paths, dissim_choice == metric_type)
            total_dissimilarity_means += means
            total_dissimilarity_variances += variances
        
        # Subsample paths such that there are no more than subsampled_pathhops hops
        if hop_skip_limit is not None:
            for i in range(len(paths)):
                l = int(min(max(total_dissimilarity_means[i] / hop_skip_limit[i], 1), path_hops[i]))
                paths[i,:l+1] = paths[i, np.linspace(0, path_hops[i], l+1, dtype = np.int32)]
                paths[i,l+1:] = paths[i, -1]
                path_hops[i] = l
    
        return paths, path_hops, total_dissimilarity_means, total_dissimilarity_variances

class CSIProviderLayer(keras.layers.Layer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def set_csi(self, csi):
        self.csi = tf.constant(csi)

    def call(self, index):
        csi_cplx = tf.gather(self.csi, index)
        return tf.stack([tf.math.real(csi_cplx), tf.math.imag(csi_cplx)], axis = -1)

    def get_config(self):
        return super().get_config()

class FeatureEngineeringLayer(keras.layers.Layer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def call(self, csi):
        csi = tf.complex(csi[...,0], csi[...,1])

        csi_sum_by_array = tf.math.reduce_sum(csi, axis = (2, 3))
        sample_autocorrelations = tf.einsum("dbrmt,dbsnt->dbrsmnt", csi, tf.math.conj(csi))
        array_sample_autocorrelations = tf.einsum("dbt,dat->dabt", csi_sum_by_array, tf.math.conj(csi_sum_by_array))

        # Simple trick to make training converge to better to global optimum:
        # Also provided weighted version of horizontal sample autocorrelations (within same row)
        # It is reasonable to assume that horizontal (azimuth) information is more meaningful anyway since
        # most UEs will be somewhere on the surface.
        horiz1 = sample_autocorrelations[:,:,0,0,:,:,:] * 4
        horiz2 = sample_autocorrelations[:,:,1,1,:,:,:] * 4
        
        sample_autocorrelations_flat = tf.reshape(sample_autocorrelations, [-1, tf.math.reduce_prod(sample_autocorrelations.shape[1:])])
        array_sample_autocorrelations_flat = tf.reshape(array_sample_autocorrelations, [-1, tf.math.reduce_prod(array_sample_autocorrelations.shape[1:])])
        horiz1_flat = tf.reshape(horiz1, [-1, tf.math.reduce_prod(horiz1.shape[1:])])
        horiz2_flat = tf.reshape(horiz2, [-1, tf.math.reduce_prod(horiz2.shape[1:])])

        
        feature_input = tf.concat([tf.math.real(sample_autocorrelations_flat), tf.math.imag(sample_autocorrelations_flat),
                                  tf.math.real(array_sample_autocorrelations_flat), tf.math.imag(array_sample_autocorrelations_flat),
                                  tf.math.real(horiz1_flat), tf.math.imag(horiz1_flat),
                                  tf.math.real(horiz2_flat), tf.math.imag(horiz2_flat)], axis = -1)

        return feature_input

    def get_config(self):
        return super().get_config()


class ChannelChartingLoss(keras.losses.Loss):
    def __init__(self, timestamps, acceleration_mean = 0.0, acceleration_variance = 1.7, acceleration_weight = 0.01, name="CCLoss"):
        super().__init__(name=name)
        self.timestamps = tf.constant(timestamps, dtype=tf.float32)

        # Currently, only zero-mean acceleration models are supported
        assert(acceleration_mean == 0.0)
        
        self.acceleration_mean = acceleration_mean
        self.acceleration_variance = acceleration_variance
        self.acceleration_weight = acceleration_weight

    def acceleration(self, pred_positions):
        pred_velocities = tf.experimental.numpy.diff(pred_positions, axis = 0) / tf.experimental.numpy.diff(self.timestamps)[:,tf.newaxis]
        pred_accelerations = tf.experimental.numpy.diff(pred_velocities, axis = 0) / tf.experimental.numpy.diff(self.timestamps)[:-1,tf.newaxis]
        pred_accelerations_abs = tf.math.sqrt(tf.math.reduce_sum(pred_accelerations**2, axis = -1) + 1e-8)

        # This is the "folded normal distribution model" described in the paper that we would ideally like to use.
        # Problem: ln(exp() + exp()) is numerically not nice...
        #folded_a = -tf.square(pred_accelerations_abs - self.acceleration_mean) / (2 * self.acceleration_variance)
        #folded_b = -tf.square(pred_accelerations_abs + self.acceleration_mean) / (2 * self.acceleration_variance)
        #return -tf.math.reduce_mean(tf.math.log(tf.math.exp(folded_a) + tf.math.exp(folded_b) + 1e-25))

        # Therefore, we use a simpler model that only supports self.acceleration_mean = 0 (which is guaranteed by assertion in __init__).
        # In that case (zero-mean folded normal distribution), ln and exp cancel out nicely:
        return tf.math.reduce_mean(tf.square(pred_accelerations_abs) / self.acceleration_variance)

   
    def call(self, y_true, y_pred):
        # This is an ugly workaround, the loss function always gets y_pred as float, convert back to integer for index
        # This works as long as CSI tensor is not absolutely huge (16M+ entries), which can be assumed.
        path_hops = tf.cast(y_true[:,0], tf.int32)
        path_means = y_true[:,1]
        path_variances = y_true[:,2]
        paths = tf.cast(y_true[:,3:], tf.int32)
        path_hops = tf.minimum(path_hops, tf.shape(paths)[1] - 1)
        path_end_indices = tf.transpose([tf.range(tf.shape(y_true)[0]), path_hops])

        index_A = tf.cast(y_true[:,3], tf.int32)
        index_B = tf.cast(tf.gather_nd(paths, path_end_indices), tf.int32)

        pos_A = tf.gather(y_pred, index_A)
        pos_B = tf.gather(y_pred, index_B)

        # Acceleration loss (no applied during pre-training phase)
        acceleration_loss = self.acceleration(y_pred)

        # Geodesic loss
        # paths has shape (BATCHSIZE, longest_shorest_path)
        # path_positions has shape (BATCHSIZE, longest_shorest_path, 2), where last dimension is x/y position
        # path_positions_delta has shape (BATCHSIZE, longest_shorest_path - 1, 2), where last dimension is x/y delta
        # path_distances has shape (BATCHSIZE, longest_shorest_path - 1)
        # endpoint_distances has shape (BATCHSIZE)
        path_positions = tf.gather(y_pred, paths)
        path_positions_delta = path_positions[:,1:,:] - path_positions[:,:-1,:]
        path_distances = tf.math.sqrt(tf.math.reduce_sum(path_positions_delta**2, axis = -1) + 1e-6)
        geodesic_distance = tf.math.reduce_sum(path_distances, axis = 1)
        geodesic_loss = tf.reduce_mean(tf.square(geodesic_distance - path_means) / (path_variances + 1e-6))

        # Make sure all path distances are smaller the endpoint distances
        # Otherwise, shortest path would just go from endpoint to endpoint
        endpoint_distances = tf.math.sqrt(tf.math.reduce_sum(tf.square(pos_A - pos_B), axis = 1))
        geodesic_loss = geodesic_loss + 0.01 * tf.math.reduce_sum(tf.math.maximum(path_distances - endpoint_distances[:,tf.newaxis], 0))

        # Combination
        return geodesic_loss + self.acceleration_weight * acceleration_loss

class ChannelChart:
    def __init__(self, GDM, csi_time_domain, timestamps, min_batch_size = 1500, max_batch_size = 4000, learning_rate_initial = 1e-2, learning_rate_final = 1e-4, max_hoplength = 10.0, min_hoplength = 0.25, randomize_pathhops = False, training_batches = 2000, plot_callback = None, acceleration_mean = 0.8, acceleration_variance = 1.7, acceleration_weight = 0.01, max_pathhops = 100, memory_mode = "auto"):
        # Build forward charting function
        fcf_input = keras.Input(shape=csi_time_domain.shape[1:] + (2,), name="input", dtype = tf.float32)
        fcf_output = FeatureEngineeringLayer()(fcf_input)
        fcf_output = keras.layers.Flatten()(fcf_output)
        fcf_output = keras.layers.Dense(1024, activation = "relu")(fcf_output)
        fcf_output = keras.layers.BatchNormalization()(fcf_output)
        fcf_output = keras.layers.Dense(512, activation = "relu")(fcf_output)
        fcf_output = keras.layers.BatchNormalization()(fcf_output)
        fcf_output = keras.layers.Dense(256, activation = "relu")(fcf_output)
        fcf_output = keras.layers.BatchNormalization()(fcf_output)
        fcf_output = keras.layers.Dense(128, activation = "relu")(fcf_output)
        fcf_output = keras.layers.BatchNormalization()(fcf_output)
        fcf_output = keras.layers.Dense(64, activation = "relu")(fcf_output)
        fcf_output = keras.layers.BatchNormalization()(fcf_output)
        fcf_output = keras.layers.Dense(2, activation = "linear")(fcf_output)
        self.fcf = keras.Model(inputs=fcf_input, outputs=fcf_output, name = "ForwardChartingFunction")

        # Prepend CSI provider layer during training
        training_input = keras.layers.Input(shape = (), dtype = tf.int64)
        csiprov = CSIProviderLayer(dtype = tf.int64)
        csiprov.set_csi(csi_time_domain)
        csi_layer = csiprov(training_input)
        output = self.fcf(csi_layer)
        training_model = tf.keras.models.Model(training_input, output, name = "TrainingModel")

        effective_max_pathhops = max(1, min(int(max_pathhops), int(GDM.get_longest_shortest_path())))

        def build_y_true_batch(batch_count):
            # Determine current batch size
            batch_size = int(np.round(batch_count / training_batches * (max_batch_size - min_batch_size) + min_batch_size))

            # Round batch size to nearest steps of 200 to prevent re-tracing compute graph too often
            batch_size = max(200, int(np.round(batch_size / 200) * 200))

            # Determine number of hops for current subsampling ratio
            pathhops_length_limit = (batch_count / training_batches)**0.15 * (min_hoplength - max_hoplength) + max_hoplength
            if randomize_pathhops:
                pathhops_maxlength = np.random.uniform(pathhops_length_limit, max_hoplength, size = batch_size)
            else:
                pathhops_maxlength = np.ones(batch_size, dtype = np.float32) * pathhops_length_limit

            # Generate random short paths and assemble y_true, consisting of batch_size paths, each made up of
            # * number of path hops
            # * mean value of dissimilarity random variable
            # * variance of  dissimilarity random variable
            # * datapoint indices along path; ends with repeating last index if too few hops
            paths, path_hops, total_dissimilarity_means, total_dissimilarity_variances = GDM.get_random_short_paths(batch_size, pathhops_maxlength)
            paths = paths[:,:effective_max_pathhops + 1]
            path_hops = np.minimum(path_hops, effective_max_pathhops)
            return np.hstack([
                path_hops[:,np.newaxis],
                total_dissimilarity_means[:,np.newaxis],
                total_dissimilarity_variances[:,np.newaxis],
                paths,
            ]).astype(np.float32, copy=False)

        profile = resolve_memory_profile(
            memory_mode,
            datapoint_count=csi_time_domain.shape[0],
            total_path_count=int(GDM.predecessor_matrix.shape[0]),
            training_batches=training_batches,
            max_batch_size=max_batch_size,
            min_batch_size=min_batch_size,
            max_pathhops=effective_max_pathhops,
        )

        stop_event = None
        stream_queue = None
        if profile["stream_batches"]:
            print(
                f"[memory] ChannelChart: streaming y_true batches with bounded queue "
                f"(mode={profile['resolved_mode']}, avail_ram={profile['available_ram_gb']} GiB)",
                flush=True,
            )
            stream_queue = queue.Queue(maxsize=24)
            stop_event = threading.Event()

            def stream_producer():
                try:
                    for batch_count in range(1, training_batches + 16):
                        if stop_event.is_set():
                            break
                        y_true = build_y_true_batch(batch_count)
                        while not stop_event.is_set():
                            try:
                                stream_queue.put((batch_count, y_true), timeout=0.5)
                                break
                            except queue.Full:
                                continue
                except BaseException as exc:
                    stream_queue.put((-1, exc))

            producer_thread = threading.Thread(target=stream_producer, daemon=True)
            producer_thread.start()

            def random_pair_batch_generator():
                all_datapoints = np.arange(csi_time_domain.shape[0], dtype=np.int32)
                while True:
                    batch_count, payload = stream_queue.get()
                    if batch_count == -1:
                        raise RuntimeError(f"Batch producer failed: {payload}") from payload
                    yield all_datapoints, payload
        else:
            def batch_generator_worker(todo_queue, output_queue):
                while True:
                    batch_count = todo_queue.get()
                    if batch_count == -1:
                        output_queue.put((-1, None))
                        break
                    output_queue.put((batch_count, build_y_true_batch(batch_count)))

            y_true_pregenerated = dict()
            with tqdm(total = training_batches + 5, desc="Pre-computing training paths") as pbar:
                todo_queue = queue.Queue()
                output_queue = queue.Queue()

                for batch in tqdm(range(training_batches + 5), desc="Preparing threading inputs"):
                    todo_queue.put(batch)

                process_count = mp.cpu_count()

                for i in tqdm(range(process_count), desc="Starting Threads"):
                    todo_queue.put(-1)
                    t = threading.Thread(target = batch_generator_worker, args = (todo_queue, output_queue))
                    t.start()

                finished_processes = 0
                while finished_processes != process_count:
                    batch_count, y_true = output_queue.get()

                    if batch_count == -1:
                        finished_processes = finished_processes + 1
                    else:
                        y_true_pregenerated[batch_count] = y_true
                        pbar.update(1)

            def random_pair_batch_generator():
                all_datapoints = np.arange(csi_time_domain.shape[0], dtype=np.int32)
                batch_count = 0
                while True:
                    batch_count = batch_count + 1
                    yield all_datapoints, y_true_pregenerated[batch_count]

        random_path_dataset = tf.data.Dataset.from_generator(random_pair_batch_generator,
            output_signature=(tf.TensorSpec(shape=(csi_time_domain.shape[0]), dtype=tf.int32),
            tf.TensorSpec(shape=(None, 1 + 2 + effective_max_pathhops + 1), dtype=tf.float32)))

        # Train Forward Charting Function
        training_loss = ChannelChartingLoss(timestamps, acceleration_mean = acceleration_mean, acceleration_variance = acceleration_variance, acceleration_weight = acceleration_weight)

        learning_rate_decay_factor = learning_rate_final / learning_rate_initial

        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
                        initial_learning_rate=learning_rate_initial,
                        decay_steps=training_batches,
                        decay_rate=learning_rate_decay_factor,
                        staircase=False)

        optimizer = tf.keras.optimizers.Adam(learning_rate = lr_schedule)
        
        train_callbacks = [keras.callbacks.TerminateOnNaN()]
        train_metrics = []
        if plot_callback is not None:
            train_callbacks.append(plot_callback)
            train_metrics.append(plot_callback.metric)
        
        # Compile and fit
        training_model.compile(loss = training_loss, optimizer = optimizer, metrics = train_metrics)
        try:
            self.history = training_model.fit(random_path_dataset, steps_per_epoch = training_batches, callbacks = train_callbacks)
        finally:
            if stop_event is not None:
                stop_event.set()

    def predict(self, csi_time_domain):
        csi_time_domain_tensor = tf.constant(csi_time_domain)
        csi_time_domain_tensor_re_im = tf.stack([tf.math.real(csi_time_domain_tensor), tf.math.imag(csi_time_domain_tensor)], axis = -1)
        return self.fcf.predict(csi_time_domain_tensor_re_im)
