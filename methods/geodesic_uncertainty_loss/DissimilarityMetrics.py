import abc
import os
import tempfile
import numpy as np
import tensorflow as tf


def detect_available_ram_bytes() -> int | None:
    """Return conservative estimate of usable system/container RAM in bytes."""
    candidates: list[int] = []

    meminfo_path = "/proc/meminfo"
    if os.path.exists(meminfo_path):
        try:
            with open(meminfo_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        kb = int(line.split()[1])
                        candidates.append(kb * 1024)
                        break
        except (OSError, ValueError):
            pass

    for limit_path, usage_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        if os.path.exists(limit_path) and os.path.exists(usage_path):
            try:
                raw_lim = open(limit_path, "r", encoding="utf-8").read().strip()
                if raw_lim != "max":
                    lim = int(raw_lim)
                    use = int(open(usage_path, "r", encoding="utf-8").read().strip())
                    if 0 < lim < (1 << 60):
                        candidates.append(max(lim - use, 0))
            except (OSError, ValueError):
                pass

    if not candidates:
        try:
            import psutil  # type: ignore

            candidates.append(int(psutil.virtual_memory().available))
        except Exception:
            pass

    if not candidates and hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                candidates.append(int(pages * page_size))
        except (OSError, ValueError):
            pass

    positive = [c for c in candidates if c > 0]
    return min(positive) if positive else None


def estimate_full_memory_bytes(
    datapoint_count: int,
    total_path_count: int = 40000,
    training_batches: int = 3000,
    max_batch_size: int = 4000,
    min_batch_size: int = 500,
    max_pathhops: int = 100,
) -> int:
    """Estimate peak host RAM required by in-memory full-precision execution."""
    n = int(datapoint_count)
    # adp_mean + adp_var (float64) + realizations/work buffers (float64/int8)
    matrix_bytes = n * n * (8 + 8 + 8 + 8 + 1)
    # predecessor_matrix (int32) + choices (int8)
    path_table_bytes = int(total_path_count) * n * 5
    # Pre-generated y_true dictionary (~avg batch size) + 2.5 GiB TF/OS headroom
    avg_batch = 0.5 * (min_batch_size + max_batch_size)
    row_cols = 3 + max_pathhops + 1
    pregen_bytes = int(training_batches * avg_batch * row_cols * 4)
    headroom_bytes = int(2.5 * (1024**3))
    return matrix_bytes + path_table_bytes + pregen_bytes + headroom_bytes


def resolve_memory_profile(
    mode: str | None = "auto",
    *,
    datapoint_count: int,
    total_path_count: int = 40000,
    training_batches: int = 3000,
    max_batch_size: int = 4000,
    min_batch_size: int = 500,
    max_pathhops: int = 100,
) -> dict:
    """Select 'full' or 'low_mem' execution settings based on available device RAM."""
    requested = mode if mode is not None else os.environ.get("GEODESIC_MEMORY_MODE", "auto")
    if requested not in ("auto", "full", "low_mem"):
        raise ValueError(f"Unsupported memory_mode={requested!r}; expected 'auto', 'full', or 'low_mem'.")

    avail_bytes = detect_available_ram_bytes()
    est_full_bytes = estimate_full_memory_bytes(
        datapoint_count,
        total_path_count=total_path_count,
        training_batches=training_batches,
        max_batch_size=max_batch_size,
        min_batch_size=min_batch_size,
        max_pathhops=max_pathhops,
    )

    if requested == "auto":
        if avail_bytes is None:
            resolved = "low_mem" if datapoint_count > 5000 else "full"
        else:
            resolved = "full" if avail_bytes * 0.75 >= est_full_bytes else "low_mem"
    else:
        resolved = requested

    use_low_mem = resolved == "low_mem"
    return {
        "requested_mode": requested,
        "resolved_mode": resolved,
        "use_memmap": use_low_mem,
        "stream_batches": use_low_mem,
        "matrix_dtype": np.float32 if use_low_mem else np.float64,
        "available_ram_gb": None if avail_bytes is None else round(avail_bytes / (1024**3), 2),
        "estimated_full_ram_gb": round(est_full_bytes / (1024**3), 2),
    }

class GaussianDissimilarityMetric(abc.ABC):
    """
    Class that models an uncertain dissimilarity metric, where each dissimilarity is normally distributed.
    """

    @abc.abstractmethod
    def get_realization(self, output_matrix, variance_scale):
        """
        Retrieve a relization of the dissimilarity matrix of shape `(datapoint_count, datapoint_count)`.
        Entries with value `np.inf` mean that there is no known path according to this dissimilarity metric.
        The scale of the output must be consistent across all dissimilarity metrics.
        The convention is to provide the dissimilarities in meters.
        To speed up this processing step, the result is not provided as a return value,
        but is written to the pre-allocated buffer provided as a parameter.

        :param output_matrix: The realization of the dissimilarity matrix, NumPy array.
        :param variance_scale: Scaling factor for the variance. May want to scale down variance if number of realizations is small to achieve result close to mean.
        """
        pass

    @abc.abstractmethod
    def mean_variance_along_path(self, paths, mask):
        """
        Assuming the transmitter moves along the provided path sections of shape `(path count, maximum path length)`,
        but only along those sections where corresponding mask of same shape is True, calculate the mean and variance
        of the distribution of the summed up dissimilarities, which are assumed to be normally distributed.

        This function can model correlations between individual dissimilarities of the same type as desired.

        Different dissimilarity types are always assumed to be uncorrelated by the current model.

        The implementation with constant-hop count paths and mask allows for better vecorization as opposed to an approach
        where the paths are of variable hop count.

        :param paths: Datapoint indices of path sections, NumPy array of shape `(path count, maximum path length)`
        :param mask: Boolean NumPy Array that indicates whether path secction should be included in the sum or ignored
        :return:
            - mean_sum - Mean of sum of dissimilarities
            - variance_sum - Variance of sum of dissimilarities
        """
        pass

    @abc.abstractmethod
    def get_datapoint_count(self):
        """
        Query the number of datapoints for which this metric provides dissimilarities.
        """
        pass

    @abc.abstractmethod
    def is_contractable(self):
        """
        Query whether this type of dissimilarity metric can be contracted.
        Path contraction eliminates hops A->B->C where both hops take the same dissimilarity metric.
        This requires an implementation the returns the same mean / variance for paths A->B->C and A->C,
        which is only possible in special cases.
        """
        pass


##################################################
# Angle Delay Profile-Based Dissimilarity Metric #
##################################################
@tf.function
def compute_adp_dissimilarity_matrix(csi_array):
	output = tf.TensorArray(tf.float32, size = csi_array.shape[0])

	powers = tf.einsum("lbrmt,lbrmt->lbt", csi_array, tf.math.conj(csi_array))
	for i in tf.range(csi_array.shape[0]):
		w = csi_array[i:,:,:,:]
		h = csi_array[i,:,:,:]

		dotproducts = tf.abs(tf.square(tf.einsum("brmt,lbrmt->lbt", tf.math.conj(h), w)))
		d_new = tf.math.reduce_sum(1 - dotproducts / tf.math.real(powers[i] * powers[i:]), axis = (1, 2))
		d = tf.concat([tf.zeros(i), tf.maximum(d_new, 0)], 0)

		output = output.write(i, d)

	dissim_upper_tri = output.stack()

	return dissim_upper_tri + tf.transpose(dissim_upper_tri)

class ADPDissimilarityMetric(GaussianDissimilarityMetric):
    def __init__(self, csi_time_domain, adp_to_mean_variance_distance_func, memory_mode="auto"):
        n = int(csi_time_domain.shape[0])
        profile = resolve_memory_profile(memory_mode, datapoint_count=n)
        self.memory_mode = profile["resolved_mode"]
        adp_dissimilarity_matrix = compute_adp_dissimilarity_matrix(csi_time_domain).numpy()
        target_dtype = profile["matrix_dtype"]

        if profile["use_memmap"]:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="adp_metric_")
            self.adp_distance_mean = np.memmap(
                os.path.join(self._tmpdir.name, "mean.dat"),
                dtype=target_dtype,
                mode="w+",
                shape=(n, n),
            )
            self.adp_distance_variance = np.memmap(
                os.path.join(self._tmpdir.name, "var.dat"),
                dtype=target_dtype,
                mode="w+",
                shape=(n, n),
            )
            block_size = 1024
            for start in range(0, n, block_size):
                stop = min(start + block_size, n)
                mean_blk, var_blk = adp_to_mean_variance_distance_func(adp_dissimilarity_matrix[start:stop])
                self.adp_distance_mean[start:stop] = np.asarray(mean_blk, dtype=target_dtype)
                self.adp_distance_variance[start:stop] = np.asarray(var_blk, dtype=target_dtype)
            self.adp_distance_mean.flush()
            self.adp_distance_variance.flush()
            del adp_dissimilarity_matrix
        else:
            self._tmpdir = None
            mean_arr, var_arr = adp_to_mean_variance_distance_func(adp_dissimilarity_matrix)
            del adp_dissimilarity_matrix
            self.adp_distance_mean = np.asarray(mean_arr, dtype=target_dtype)
            self.adp_distance_variance = np.asarray(var_arr, dtype=target_dtype)

    def get_realization(self, output_matrix, variance_scale):
        n = output_matrix.shape[0]
        out_dtype = output_matrix.dtype
        output_matrix.fill(np.inf)
        block_size = 1024
        col_idx = np.arange(n)[None, :]
        for start in range(0, n, block_size):
            stop = min(start + block_size, n)
            block = np.asarray(self.adp_distance_mean[start:stop], dtype=out_dtype)
            # Keep exact upper-triangular behavior from upstream (variance term was zeros_like -> abs(mean))
            row_idx = np.arange(start, stop)[:, None]
            mask = np.isfinite(block) & (col_idx >= row_idx)
            if np.any(mask):
                out_block = output_matrix[start:stop]
                out_block[mask] = np.abs(block[mask])
        for start in range(0, n, block_size):
            stop = min(start + block_size, n)
            for j in range(start + 1, stop):
                output_matrix[j, start:j] = output_matrix[start:j, j]
            if stop < n:
                output_matrix[stop:, start:stop] = output_matrix[start:stop, stop:].T

    def mean_variance_along_path(self, paths, mask):
        # Assume that ADP dissimilarity observations are perfectly uncorrelated
        mean = self.adp_distance_mean[paths[:,:-1], paths[:,1:]]
        variance = self.adp_distance_variance[paths[:,:-1], paths[:,1:]]

        mean_sum = np.sum(np.where(mask, mean, 0), axis = 1)
        variance_sum = np.sum(np.where(mask, variance, 0), axis = 1)

        return mean_sum, variance_sum

    def get_datapoint_count(self):
        return self.adp_distance_mean.shape[0]

    def is_contractable(self):
        return False

    def estimate_velocity(self, timestamps):
        # TODO: Estimate true velocity from ADP dissimilarities
        pass

#############################################
# Velocity Model-Based Dissimilarity Metric #
#############################################

class SimpleGaussianProcess:
    """
    Models a stationary Gaussian stochastic process that is either perfectly uncorrelated
    or perfectly correlated.
    """
    def __init__(self, process_mean, process_variance, perfectly_correlated):
        # Here, we only model the extreme cases of the Gaussian process being perfectly correlated
        # (then perfectly_correlated = True) or perfectly uncorrelated (then perfectly_correlated = False)
        self.process_mean = process_mean
        self.process_variance = process_variance
        self.perfectly_correlated = perfectly_correlated

    # Compute the distribution of a random variable that is the sum of the integration of a gaussian process
    # over multiple intervals from t_a to t_b. Needs to take into account that the integrals are correlated.
    def get_sum_of_interval_integrals_mean_variance(self, t_a, t_b, mask):
        # t_a and t_b have shape (:, interval_count)
        total_delta_t = np.sum(np.where(mask, np.abs(t_b - t_a), 0), axis = 1)
        integrated_mean = self.process_mean * total_delta_t

        if self.perfectly_correlated:
            integrated_variance = total_delta_t**2 * self.process_variance
        else:
            integrated_variance = total_delta_t * self.process_variance

        return integrated_mean, integrated_variance

    def get_realization(self, t, variance_scale):
        if self.perfectly_correlated:
            # Constrained random sampling: Make sure realization is within 1 standard deviation of mean in perfectly correlated case,
            # otherwise can get unlucky with result due to limited realization count
            return np.random.normal(self.process_mean, np.sqrt(self.process_variance * variance_scale)) * np.ones_like(t)[np.newaxis,:]
        else:
            return np.abs(np.random.normal(self.process_mean, np.sqrt(self.process_variance * variance_scale), size = (realization_count, len(t))))

class VelocityDissimilarityMetric(GaussianDissimilarityMetric):
    def __init__(self, velocity_mean, velocity_variance, perfectly_correlated, timestamps):
        # Model absolute value of velocity (speed) as Gaussian process
        self.velocity_model = SimpleGaussianProcess(velocity_mean, velocity_variance, perfectly_correlated)
        self.timestamps = timestamps

    def get_realization(self, output_matrix, variance_scale):
        velocities = self.velocity_model.get_realization(self.timestamps[:-1], variance_scale)
        # Keep prefix-sum displacement accumulation in float64 to avoid drift across long sequences.
        displacements = np.concatenate([[0.0], np.cumsum(velocities * np.diff(self.timestamps), dtype=np.float64)])
        n = len(displacements)
        out_dtype = output_matrix.dtype
        hop = out_dtype.type(1e-5)
        for start in range(0, n, 1024):
            stop = min(start + 1024, n)
            blk = np.abs(displacements[None, :] - displacements[start:stop, None]).astype(out_dtype, copy=False)
            output_matrix[start:stop] = blk + hop
        np.fill_diagonal(output_matrix, 0.0)

    def mean_variance_along_path(self, paths, mask):
        t_a = self.timestamps[paths[:,:-1]]
        t_b = self.timestamps[paths[:,1:]]

        return self.velocity_model.get_sum_of_interval_integrals_mean_variance(t_a, t_b, mask)

    def is_contractable(self):
        return True

    def get_datapoint_count(self):
        return self.timestamps.shape[0]
