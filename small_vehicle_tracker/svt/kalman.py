import numpy as np


class BoxKalman:
    def __init__(self, config):
        self.config = config
        self.transition = np.eye(6)
        self.transition[0, 4] = 1.0
        self.transition[1, 5] = 1.0
        self.observation = np.zeros((4, 6))
        self.observation[:4, :4] = np.eye(4)

    def initiate(self, measurement, scale):
        cfg = self.config
        mean = np.zeros(6)
        mean[:4] = measurement
        sigmas = np.array(
            [
                cfg.init_pos_frac * scale,
                cfg.init_pos_frac * scale,
                cfg.init_size_frac * scale,
                cfg.init_size_frac * scale,
                cfg.init_vel_frac * scale,
                cfg.init_vel_frac * scale,
            ]
        )
        return mean, np.diag(np.square(sigmas))

    def process_noise(self, scale):
        cfg = self.config
        accel_var = (cfg.accel_frac * scale) ** 2
        noise = np.zeros((6, 6))
        for axis in range(2):
            noise[axis, axis] = 0.25 * accel_var
            noise[axis, axis + 4] = 0.5 * accel_var
            noise[axis + 4, axis] = 0.5 * accel_var
            noise[axis + 4, axis + 4] = accel_var
        size_var = (cfg.size_drift_frac * scale) ** 2
        noise[2, 2] = size_var
        noise[3, 3] = size_var
        return noise

    def measurement_noise(self, scale, score):
        cfg = self.config
        confidence_factor = 1.0 + max(0.0, 1.0 - float(score))
        pos_sigma = max(cfg.measure_pos_frac * scale, cfg.measure_min_px) * confidence_factor
        size_sigma = max(cfg.measure_size_frac * scale, cfg.measure_min_px) * confidence_factor
        return np.diag(np.square([pos_sigma, pos_sigma, size_sigma, size_sigma]))

    def predict(self, mean, cov, scale):
        mean = self.transition @ mean
        cov = self.transition @ cov @ self.transition.T + self.process_noise(scale)
        return mean, 0.5 * (cov + cov.T)

    def update(self, mean, cov, measurement, scale, score):
        noise = self.measurement_noise(scale, score)
        innovation_cov = self.observation @ cov @ self.observation.T + noise
        gain = np.linalg.solve(innovation_cov, self.observation @ cov).T
        residual = np.asarray(measurement, dtype=np.float64) - self.observation @ mean
        new_mean = mean + gain @ residual
        identity = np.eye(6)
        joseph_left = identity - gain @ self.observation
        new_cov = joseph_left @ cov @ joseph_left.T + gain @ noise @ gain.T
        return new_mean, 0.5 * (new_cov + new_cov.T)
