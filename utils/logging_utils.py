import os
import sys

class Tee:
    def __init__(self, console_stream, log_file):
        self.console = console_stream
        self.log = log_file

    def _safe_log_write(self, data):
        try:
            self.log.write(data)
            self.log.flush()
        except (ValueError, OSError):
            # During interpreter shutdown the log stream may already be closed.
            pass

    def write(self, data):
        try:
            self.console.write(data)
            self.console.flush()
        except (ValueError, OSError):
            pass
        if '\r' in data and '\n' not in data:
            return
        self._safe_log_write(data)

    def flush(self):
        try:
            self.console.flush()
        except (ValueError, OSError):
            pass
        try:
            self.log.flush()
        except (ValueError, OSError):
            pass

class EarlyStopper:
    def __init__(self, patience=10, min_delta=0, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif (self.mode == 'max' and score < self.best_score + self.min_delta) or \
             (self.mode == 'min' and score > self.best_score - self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
