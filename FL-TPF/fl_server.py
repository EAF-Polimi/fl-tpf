import flwr as fl
import numpy as np

class FederatedTrialStrategy(fl.server.strategy.Strategy):
    def __init__(self, dim_ps, dim_cox, tol=1e-5, max_rounds=50):
        """
        :param dim_ps: dimension of logistic regression parameters
        :param dim_cox: dimension of Cox parameters
        """
        self.beta_ps = np.zeros(dim_ps)   # Propensity model parameters
        self.beta_cox = np.zeros(dim_cox) # Cox model parameters
        self.tol = tol
        self.max_rounds = max_rounds
        self.round_num = 0
        self.phase = "propensity"  # start with propensity model

    def configure_fit(self, rnd, parameters, client_manager):
        # Tell clients current phase and params
        config = {
            "phase": self.phase,
        }
        if self.phase == "propensity":
            config["beta_ps"] = self.beta_ps.tolist()
        else:
            config["beta_cox"] = self.beta_cox.tolist()
        return [], config

    def aggregate_fit(self, rnd, results, failures):
        # If no clients responded, skip
        if not results:
            return [], {}

        metrics = [r.metrics for r in results]

        if self.phase == "propensity":
            # Aggregate logistic regression stats
            score_sum = np.sum([np.array(m["U_local_ps"]) for m in metrics], axis=0)
            hess_sum = np.sum([np.array(m["H_local_ps"]) for m in metrics], axis=0)
            delta = np.linalg.solve(hess_sum, score_sum)
            self.beta_ps += delta

            # Check convergence
            if np.linalg.norm(delta) < self.tol or self.round_num >= self.max_rounds:
                # Move to Cox fitting next
                self.phase = "cox"
                self.round_num = 0
            else:
                self.round_num += 1

        else:  # "cox" phase
            # Aggregate Cox score/Hessian
            score_sum = np.sum([np.array(m["U_local_cox"]) for m in metrics], axis=0)
            hess_sum = np.sum([np.array(m["H_local_cox"]) for m in metrics], axis=0)
            delta = np.linalg.solve(hess_sum, score_sum)
            self.beta_cox += delta

            # Check convergence
            if np.linalg.norm(delta) < self.tol or self.round_num >= self.max_rounds:
                # Training complete: do not change phase further
                pass
            else:
                self.round_num += 1

        return [], {}

    def evaluate(self, parameters, config):
        return {}

def start_server(dim_ps, dim_cox):
    strategy = FederatedTrialStrategy(dim_ps, dim_cox)
    fl.server.start_server(strategy=strategy, config={"num_rounds": 200})
