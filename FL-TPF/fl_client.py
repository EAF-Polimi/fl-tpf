import flwr as fl
import numpy as np
import pandas as pd

from TrialPathfinder.utils import generate_survival_data, generate_trial_cox

def logistic_score_and_hessian(X, y, beta): #TODO move to utils find instance
    # logistic probability
    p = 1.0 / (1.0 + np.exp(-X.dot(beta)))
    # score
    U = X.T.dot(y - p)
    # weighted design for Hessian
    W = p * (1 - p)
    # Hessian
    H = X.T.dot(W[:, None] * X)
    return U, H

def compute_local_score_hessian(data_cox, beta):
    import numpy as np

    X = data_cox.drop(columns=["duration", "event", "weights"]).values
    T, E = data_cox["duration"].values, data_cox["event"].values

    risk = np.exp(X.dot(beta))
    U = np.zeros_like(beta)
    H = np.zeros((beta.shape[0], beta.shape[0]))

    unique_times = np.unique(T[E == 1])
    for t in unique_times:
        mask_risk = (T >= t)
        denom = np.sum(risk[mask_risk])
        xbar = np.sum(risk[mask_risk, None] * X[mask_risk], axis=0) / denom

        mask_event = (T == t) & (E == 1)
        U += np.sum(X[mask_event] - xbar, axis=0)

        # second moment
        S2 = np.sum(risk[mask_risk][:, None, None] *
                    (X[mask_risk][:, :, None] @ X[mask_risk][:, None, :]), axis=0) / denom
        H += S2 - np.outer(xbar, xbar)

    return U, H


class TrialClient(fl.client.NumPyClient):
    def __init__(self, local_cohort, local_features, treatment_name, control_name,
                 covariates_cont=None, covariates_cat=None):
        self.cohort = local_cohort
        self.features = local_features
        self.treatment_name = treatment_name
        self.control_name = control_name
        self.cov_cont = covariates_cont or []
        self.cov_cat = covariates_cat or []

    def fit(self, parameters, config):
        phase = config["phase"]

        # Phase 1: Propensity model
        if phase == "propensity":
            beta_ps = np.array(config["beta_ps"])
            return self._fit_propensity(beta_ps)

        # Phase 2: Cox model
        else:
            beta_cox = np.array(config["beta_cox"])
            return self._fit_cox(beta_cox)

    def _fit_propensity(self, beta_ps):
        """Compute local gradient and Hessian for logistic regression."""
        # prepare X, y from local data
        survival = generate_survival_data(
            self.features, self.cohort.name_PatientID,
            covariates=self.cov_cont + self.cov_cat,
        )
        # treatment indicator
        X = pd.get_dummies(survival[self.cov_cont + self.cov_cat], drop_first=True).values
        y = (survival["treatment"] == 1).astype(int).values

        # logistic score and Hessian
        p = 1.0 / (1.0 + np.exp(-X.dot(beta_ps)))
        U_local = X.T.dot(y - p)
        W = p * (1.0 - p)
        H_local = X.T.dot(W[:, None] * X)

        return [], {"U_local_ps": U_local.tolist(), "H_local_ps": H_local.tolist()}

    def _fit_cox(self, beta_cox):
        """Compute local score and Hessian for Cox partial likelihood."""
        survival = generate_survival_data(
            self.features, self.cohort.name_PatientID,
            covariates=self.cov_cont + self.cov_cat,
        )
        trial_data = generate_trial_cox(
            self.cohort, survival,
            self.treatment_name, self.control_name,
            covariates_cont=self.cov_cont,
            covariates_cat=self.cov_cat,
        )

        # Compute local Cox score/Hessian
        U_local, H_local = compute_local_score_hessian(trial_data, beta_cox)

        return [], {"U_local_cox": U_local.tolist(), "H_local_cox": H_local.tolist()}

    def evaluate(self, parameters, config):
        return {}

def start_client(local_cohort, local_features, **kwargs):
    fl.client.start_numpy_client("localhost:8080",
                                 TrialClient(local_cohort, local_features, **kwargs))
