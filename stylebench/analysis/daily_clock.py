"""Daily survival histories and a logistic hazard with one optional age predictor."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class DailyHistory:
    """One row per observable day, grouped by input version, including zero-day versions."""

    def __init__(self, traces, landmark=3, seconds_per_day=86400):
        days, caller_ages, events = [], [], []
        for trace in traces:
            times = np.asarray(trace["times"], dtype=np.int64)
            if len(times) < landmark or np.any(np.diff(times) < 0) or trace["end_time"] < times[-1]:
                raise ValueError("Invalid tick chronology or censoring boundary")
            start = times[landmark - 1]
            complete_days = (trace["end_time"] - start) // seconds_per_day
            observed = trace["observed_change"]
            age = np.arange(complete_days + int(observed))
            days.append(age)
            # Strict history at interval open. Even another commit with the same timestamp is excluded.
            caller_ages.append(np.searchsorted(times[landmark:], start + seconds_per_day * age, side="left"))
            events.append((age == complete_days) & observed)
        self.size = len(traces)
        self.lengths = np.asarray([len(t) for t in days])
        self.version = np.repeat(np.arange(self.size), self.lengths)
        self.events = np.concatenate(events)
        self.ages = {"wall": np.concatenate(days), "caller": np.concatenate(caller_ages)}

    def clock(self, name, scaling=None):
        if name == "none":
            return np.empty((len(self.events), 0)), []
        age = np.log1p(self.ages[name])
        if scaling is None:
            scaling = [float(age.mean()), max(float(age.std()), 1e-8)]
        return ((age - scaling[0]) / scaling[1])[:, None], scaling


class DailyHazard:
    """Shared version features avoid copying the 768-D embedding for every day at risk."""

    def fit(self, features, history, clock, penalty):
        n = features.shape[1] + 1
        age, scale = history.clock(clock)
        owner, events = history.version, history.events

        def objective(params):
            intercept, weights = params[0], params[1:n]
            logits = (intercept + features @ weights)[owner] + age @ params[n:]
            residual = expit(logits) - events
            loss = np.sum(np.logaddexp(0., logits) - events * logits)
            loss += (np.logaddexp(0., intercept) + np.logaddexp(0., -intercept)) / 2
            loss += penalty * (params[1:] @ params[1:]) / 2
            grad = np.r_[residual.sum() + expit(intercept) - .5,
                         features.T @ np.bincount(owner, weights=residual, minlength=history.size),
                         age.T @ residual]
            grad[1:] += penalty * params[1:]
            return loss, grad

        result = minimize(objective, np.zeros(n + age.shape[1]), jac=True, method="L-BFGS-B",
                          options={"ftol": 1e-13, "gtol": 1e-7, "maxiter": 2000})
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(result.message)
        self.params = dict(clock=clock, scaling=scale, intercept=float(result.x[0]),
                           features=result.x[1:n].tolist(), age=result.x[n:].tolist())
        return self

    def score(self, features, history):
        params = self.params
        age, _ = history.clock(params["clock"], params["scaling"])
        logits = (params["intercept"] + features @ np.array(params["features"]))[history.version]
        logits += age @ np.array(params["age"])
        values = history.events * logits - np.logaddexp(0., logits)
        return np.bincount(history.version, weights=values, minlength=history.size)
