import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix


class Classifier:
    """
    Class to run basic decoding algorithms on EEG data.

    Parameters:
        labels (list): List of integer labels to be used for decoding
        classifier (sklearn classifier), default LogisticRegression: Classifier to be used for decoding
        scaler (sklearn scaler), default StandardScaler: Scaler to be used for decoding
    """

    def __init__(self, labels, classifier=None, scaler=None):
        self.labels = labels
        self.n_labels = len(labels)
        if classifier is not None:
            self.classifier = classifier
        else:
            self.classifier = LogisticRegression()
        if scaler is not None:
            self.scaler = scaler
        else:
            self.scaler = StandardScaler()
        self.rng = np.random.default_rng()

    def _standardize(self, X_train, X_test):
        """
        Helper function to standardize data.
        Standardizes test to mean and std of the training set

        Args:
            X_train (np.array): Training data
            X_test (np.array): Testing data

        """

        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)
        return X_train, X_test

    def _get_acc(self, X_test, y_train, y_test):
        """
        Helper function that computes accuracy, but only for test trials whose labels were present in the training set
        """
        preds = self.classifier.predict(X_test)
        labeled_test = [i for i, y in enumerate(y_test) if y in np.unique(y_train)]
        acc = np.mean(preds[labeled_test] == y_test[labeled_test])
        return acc

    def _fit(self, X_train, y_train):
        X_train, _ = self._standardize(X_train, X_train)
        self.classifier.fit(X_train, y_train)

    def _decode(self, X_train, X_test, y_train, y_test, fit=True):
        """
        Helper function to return decoding metrics on a single timepoint

        Args:
            X_train (np.ndarray): Training data
            X_test (np.ndarray): Testing data
            y_train (np.ndarray): Training labels
            y_test (np.ndarray): Testing labels

        Returns:
            acc (float): Classification accuracy on test set
            acc_shuff (float): Accuracy on shuffled test set, empirical chance
            conf_mat (np.ndarray, shape (n_labels,n_labels)): Confusion matrix for each condition
            confidence_scores (np.ndarray, shape (n_labels)): Confidence scores for each condition present in the test set
        """

        X_train, X_test = self._standardize(X_train, X_test)
        if fit:
            self.classifier.fit(X_train, y_train)

        acc = self._get_acc(X_test, y_train, y_test)  # get accuracy score
        acc_shuff = self._get_acc(X_test, y_train, self.rng.permutation(y_test))
        conf_mat = confusion_matrix(y_test, y_pred=self.classifier.predict(X_test), labels=self.labels)

        confidence_scores = np.full(self.n_labels, np.nan)
        confidence_scores_all = self.classifier.decision_function(X_test)
        for i, ss in enumerate(self.labels):
            confidence_scores[i] = confidence_scores_all[y_test == ss].mean()  # get average score for each condition

        return acc, acc_shuff, conf_mat, confidence_scores

    def decode_across_time(self, X_train, X_test, y_train, y_test):
        """
        Main function to run decoding across each timepoint

        Args:
            X_train (np.ndarray, shape (n_bins,n_channels,n_times)): Training data
            X_test (np.ndarray, shape (n_bins,n_channels,n_times)): Testing data
            y_train (np.ndarray, shape (n_bins)): Training labels
            y_test (np.ndarray, shape (n_bins)): Testing labels


        Returns:
            accs (np.ndarray, shape (n_times, n_times)): Classification accuracy on test set for each timepoint
            accs_shuff (np.ndarray, shape (n_times, n_times)): Accuracy on shuffled test set, empirical chance for each timepoint
            conf_mats (np.ndarray, shape (n_labels,n_labels,n_times, n_times)): Confusion matrix for each condition for each timepoint
            confidence_scores (np.ndarray, shape (n_labels,n_times, n_times)): Confidence scores for each condition present in the test set for each timepoint


        """
        ntimes = X_train.shape[2]
        accs = np.full(ntimes, np.nan)
        accs_shuff = np.full(ntimes, np.nan)
        conf_mats = np.full((self.n_labels, self.n_labels, ntimes), np.nan)
        confidence_scores = np.full((self.n_labels, ntimes), np.nan)

        for itime in range(ntimes):
            (
                accs[itime],
                accs_shuff[itime],
                conf_mats[:, :, itime],
                confidence_scores[:, itime],
            ) = self._decode(X_train[:, :, itime], X_test[:, :, itime], y_train, y_test)

        return accs, accs_shuff, conf_mats, confidence_scores

    def decode_from_window(self, X_train, X_test, y_train, y_test, train_mask):
        """Fit ONE classifier on a time-averaged training pattern, then project
        every test timepoint onto it.

        Why this exists alongside temporally_generalize. Averaging the TG matrix
        over a block of training times is not the same estimator as this: averaging
        activity BEFORE fitting raises the signal-to-noise of the training patterns,
        whereas averaging predictions AFTER fitting does not. This is therefore the
        more sensitive test of a specific directional claim ("does the delay-period
        code reach the test period?"), while temporally_generalize is the more
        general description that assumes no stationarity. Run both.

        Args:
            X_train (np.ndarray, shape (n_bins, n_channels, n_times))
            X_test  (np.ndarray, shape (n_bins, n_channels, n_times))
            y_train (np.ndarray, shape (n_bins))
            y_test  (np.ndarray, shape (n_bins))
            train_mask (np.ndarray[bool], shape (n_times,)): timepoints to average
                over for training. Caller is responsible for making sure the
                averaged window does not overlap the period being tested -- note
                that a bin centre carries +/- t_win/2 of data around it.

        Returns:
            Same four arrays as decode_across_time, with the same shapes, so that
            everything downstream (confidenceScores contrasts, hyperplane plots,
            significance testing) works without modification.
        """
        train_mask = np.asarray(train_mask, dtype=bool)
        if not train_mask.any():
            raise ValueError("train_mask selects no timepoints")
        # One fixed training pattern per trial/bin.
        X_tr = X_train[:, :, train_mask].mean(-1)

        ntimes = X_test.shape[2]
        accs = np.full(ntimes, np.nan)
        accs_shuff = np.full(ntimes, np.nan)
        conf_mats = np.full((self.n_labels, self.n_labels, ntimes), np.nan)
        confidence_scores = np.full((self.n_labels, ntimes), np.nan)

        for itime in range(ntimes):
            # Refit each iteration only because _standardize fits the scaler on the
            # training data it is handed; X_tr is constant, so the resulting
            # hyperplane is identical every time. Kept this way so the numerical
            # path is exactly _decode's and cannot drift from it.
            (
                accs[itime],
                accs_shuff[itime],
                conf_mats[:, :, itime],
                confidence_scores[:, itime],
            ) = self._decode(X_tr, X_test[:, :, itime], y_train, y_test, fit=True)

        return accs, accs_shuff, conf_mats, confidence_scores

    def temporally_generalize(self, X_train, X_test, y_train, y_test):
        """
        Perform temporal generalization by training and testing a classifier
        across different time points and calculating accuracy, shuffled accuracy,
        confusion matrices, and confidence scores.

        Parameters:
        X_train : ndarray
            Training data of shape (n_samples, n_features, n_times).
        X_test : ndarray
            Testing data of shape (n_samples, n_features, n_times).
        y_train : ndarray
            Labels for the training data of shape (n_samples,).
        y_test : ndarray
            Labels for the testing data of shape (n_samples,).

        Returns:
        accs : ndarray
            Accuracy scores of shape (n_times, n_times) for each pair of train and test times.
        accs_shuff : ndarray
            Shuffled accuracy scores of shape (n_times, n_times) for each pair of train and test times.
        conf_mats : ndarray
            Confusion matrices of shape (n_labels, n_labels, n_times, n_times) for each pair of train and test times.
        confidence_scores : ndarray
            Confidence scores of shape (n_labels, n_times, n_times) for each pair of train and test times.
        """
        ntimes = X_train.shape[2]
        accs = np.full((ntimes, ntimes), np.nan)
        accs_shuff = np.full((ntimes, ntimes), np.nan)
        conf_mats = np.full((self.n_labels, self.n_labels, ntimes, ntimes), np.nan)
        confidence_scores = np.full((self.n_labels, ntimes, ntimes), np.nan)

        for itime in range(ntimes):  # train times
            self._fit(X_train[:, :, itime], y_train)
            for jtime in range(ntimes):  # test times
                (
                    accs[itime, jtime],
                    accs_shuff[itime, jtime],
                    conf_mats[:, :, itime, jtime],
                    confidence_scores[:, itime, jtime],
                ) = self._decode(X_train[:, :, itime], X_test[:, :, jtime], y_train, y_test, fit=False)

        return accs, accs_shuff, conf_mats, confidence_scores
