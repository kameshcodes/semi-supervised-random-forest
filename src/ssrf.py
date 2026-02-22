import numpy as np
from sklearn.ensemble import RandomForestClassifier


def train_initial_rf(X, y, n_estimators, random_state):
    """
    train a basic random forest with just the labeled data.
    this is the starting point before we add any unlabeled stuff.
    uses out-of-bag scoring to estimate how good it is.
    """
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        oob_score=True,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X, y)
    return rf


def sharpen_probabilities(proba, temperature, alpha):
    """
    make the predictions more or less confident depending on temperature.
    high temp = predictions are wishy washy (close to random guessing).
    low temp = predictions are very confident (close to one answer only).
    """
    beta = alpha / temperature
    p = np.clip(proba, 1e-12, 1.0)
    
    # raise to power and re-normalize
    p_sharp = p ** beta
    row_sums = p_sharp.sum(axis=1, keepdims=True)
    p_sharp = p_sharp / row_sums
    
    return p_sharp


def select_confident_samples(p_sharp, n_classes, beta):
    """
    pick the unlabeled samples where the model is pretty sure about its guess.
    uses a threshold to filter out the ones it's not confident about.
    returns which samples to use and how confident it was on each one.
    """
    max_probs = p_sharp.max(axis=1)
    
    # at minimum, should be better than random guessing
    threshold = min(0.5, (1.0 / n_classes) + 0.1 * beta)
    mask = max_probs >= threshold
    
    return mask, max_probs


def sample_pseudo_labels(p_sharp, classes, rng):
    """
    make up labels for the unlabeled data based on what the model thinks.
    instead of just picking the most likely class, we randomly sample
    based on the probabilities so we get more variety in the fake labels.
    """
    n = len(p_sharp)
    labels = np.zeros(n, dtype=classes.dtype)
    for i in range(n):
        labels[i] = rng.choice(classes, p=p_sharp[i])
    return labels


def build_combined_dataset(X_labeled, y_labeled, X_pseudo, pseudo_labels, confidences):
    """
    combine the real labeled data with the fake labeled data we just created.
    real stuff gets more weight so it dont get drowned out by the fake ones.
    also weights the fake stuff by how confident the model was.
    """
    n_labeled = len(y_labeled)
    n_pseudo = len(pseudo_labels)
    
    X_all = np.vstack([X_labeled, X_pseudo])
    y_all = np.concatenate([y_labeled, pseudo_labels])
    
    # labeled weight = ratio so total labeled weight ~ total pseudo weight
    labeled_w = max(1.0, n_pseudo / n_labeled)
    weights = np.concatenate([
        np.full(n_labeled, labeled_w),   # labeled: upweighted
        confidences,                      # pseudo: weighted by confidence
    ])
    
    return X_all, y_all, weights


def retrain_rf(X, y, weights, n_estimators, random_state):
    """
    train a new random forest using both labeled and fake labeled data.
    some samples get more influence in training based on their weights.
    labeled ones are heavier so they matter more.
    """
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        oob_score=True,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X, y, sample_weight=weights)
    return rf


def get_oob_error(rf):
    """
    get how bad the error is on out-of-bag samples.
    basically a measure of how well the model generalizes.
    lower = better. its built in to how random forests work.
    """
    return 1.0 - rf.oob_score_


# ---- Main SSRF class ----

class SemiSupervisedRandomForest:
    """
    a random forest that learns from both labeled and unlabeled data.
    starts by training on the labeled samples, then keeps adding predictions
    from the unlabeled ones if the model is confident enough.
    use fit() to train it, then predict() or predict_proba() to get results.
    """
    
    def __init__(self, n_estimators=100, t_start=1.0, t_end=0.01,
                 alpha_da=3.0, cooling_rate=0.8, max_iter=25,
                 random_state=42, verbose=True):
        self.n_estimators = n_estimators
        self.t_start = t_start
        self.t_end = t_end
        self.alpha_da = alpha_da
        self.cooling_rate = cooling_rate
        self.max_iter = max_iter
        self.random_state = random_state
        self.verbose = verbose
        
        self.model_ = None
        self.history_ = []
    
    def fit(self, X_labeled, y_labeled, X_unlabeled):
        """
        train the model using both labeled and unlabeled data.
        starts with just the labeled stuff to build a basic model,
        then keeps adding fake labels for the unlabeled data if theyre
        confident predictions. does this in a loop getting stricter each time.
        """
        classes = np.unique(y_labeled)
        n_classes = len(classes)
        rng = np.random.RandomState(self.random_state)
        
        # step 1: train on labeled data only
        init_rf = train_initial_rf(X_labeled, y_labeled,
                                   self.n_estimators, self.random_state)
        init_oobe = get_oob_error(init_rf)
        
        best_rf = init_rf
        best_oobe = init_oobe
        
        if self.verbose:
            n_l, n_u = len(y_labeled), len(X_unlabeled)
            print(f"\n{'-'*65}")
            print(f"  SSRF  |  labeled data={n_l}  unlabeled data={n_u}")
            print(f"  Initial OOB error with {n_l} labeled samples: {init_oobe:.4f}")

            print(f"{'-'*65}")
            print(f"  {'Ep':>4}  {'Temp':>7}  {'Beta':>6}  "
                  f"{'OOBE':>7}  {'#Pseudo':>7}  Status")
            print(f"  {'--':>4}  {'-------':>7}  {'------':>6}  "
                  f"{'-------':>7}  {'-------':>7}  ------")
        
        # step 2: annealing loop
        T = self.t_start
        self.history_ = []
        
        for epoch in range(1, self.max_iter + 1):
            if T < self.t_end:
                if self.verbose:
                    print(f"  [STOP] T={T:.4f} < {self.t_end}")
                break
            
            beta = self.alpha_da / T
            
            # predict on unlabeled data using current best model
            proba = best_rf.predict_proba(X_unlabeled)
            
            # sharpen predictions
            p_sharp = sharpen_probabilities(proba, T, self.alpha_da)
            
            # pick confident samples
            mask, max_probs = select_confident_samples(p_sharp, n_classes, beta)
            n_pseudo = mask.sum()
            
            if n_pseudo == 0:
                self.history_.append({
                    "epoch": epoch, "T": T, "oobe": None,
                    "n_pseudo": 0, "status": "skip"
                })
                if self.verbose:
                    print(f"  {epoch:4d}  {T:7.4f}  {beta:6.1f}  "
                          f"{'N/A':>7}  {0:7d}  skip")
                
                # inverse cooling
                T = self.t_start / (1 + self.cooling_rate * epoch)
                continue
            
            # sample pseudo-labels from the sharpened distribution
            pseudo_labels = sample_pseudo_labels(
                p_sharp[mask], classes, rng
            )
            
            # combine labeled + pseudo-labeled
            X_comb, y_comb, weights = build_combined_dataset(
                X_labeled, y_labeled,
                X_unlabeled[mask], pseudo_labels, max_probs[mask]
            )
            
            # retrain
            new_rf = retrain_rf(X_comb, y_comb, weights,
                                self.n_estimators, self.random_state + epoch)
            oobe = get_oob_error(new_rf)
            
            # keep if improved
            if oobe <= best_oobe:
                best_oobe = oobe
                best_rf = new_rf
                status = "improved"
            elif oobe <= init_oobe:
                best_rf = new_rf
                status = "ok"
            else:
                status = "reverted"
            
            self.history_.append({
                "epoch": epoch, "T": T, "oobe": round(oobe, 4),
                "n_pseudo": int(n_pseudo), "status": status
            })
            
            if self.verbose:
                print(f"  {epoch:4d}  {T:7.4f}  {beta:6.1f}  "
                      f"{oobe:7.4f}  {n_pseudo:7d}  {status}")
            
            # inverse cooling
            T = self.t_start / (1 + self.cooling_rate * epoch)
        
        # step 3: airbag - if we made things worse, go back
        if best_oobe > init_oobe:
            self.model_ = init_rf
            if self.verbose:
                print(f"\n  [AIRBAG] reverting to supervised RF")
        else:
            self.model_ = best_rf
            if self.verbose:
                print(f"\n  Final SSRF OOBE: {init_oobe:.4f} -> {best_oobe:.4f}\n")
        
        
        return self
    
    def predict(self, X):
        """
        predict which class each sample belongs to.
        returns the class label for each row in X.
        """
        return self.model_.predict(X)
    
    def predict_proba(self, X):
        """
        get probabilities for each class instead of just a yes/no answer.
        shows how confident the model is that each sample belongs to each class.
        """
        return self.model_.predict_proba(X)
    
    def score(self, X, y):
        """
        check what percent of the predictions was right.
        returns a number from 0 to 1 where 1 is perfect.
        """
        from sklearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))
