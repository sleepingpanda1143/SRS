import numpy as np
from dataclasses import dataclass
from statsmodels.tsa.seasonal import STL
import copy

@dataclass
class DecompResult:
    seasonal: np.ndarray
    trend:    np.ndarray
    resid:    np.ndarray
    params:   dict

def _make_odd_ge(n, ge=3, maxval=None):
    n = max(int(n), int(ge))
    if n % 2 == 0:
        n += 1
    if maxval is not None:
        if n > maxval:
            n = maxval if maxval % 2 == 1 else maxval - 1
    return n

def _next_odd_gt(n):
    return n + 2 if n % 2 == 1 else n + 1

def decompose(series, period, robust=True, seasonal=None, trend=None, low_pass=None):
    x = np.asarray(series, dtype=float).reshape(-1)

    if period >= len(x):
        period = max(3, len(x) // 2)
        if period % 2 == 0:
            period -= 1

    if seasonal is None:
        seasonal = _make_odd_ge(period, ge=3, maxval=len(x)-1)

    if trend is None:
        guess = int(1.5 * period)
        trend = _make_odd_ge(guess, ge=seasonal+2, maxval=len(x)-1)

    if low_pass is None:
        lp = max(seasonal, _next_odd_gt(period))
        low_pass = _make_odd_ge(lp, ge=_next_odd_gt(period), maxval=len(x)-1)
        if low_pass <= period:
            low_pass = _next_odd_gt(period)
            if low_pass > len(x)-1:
                low_pass = len(x)-1 if (len(x)-1) % 2 == 1 else len(x)-2

    print(f"[STL.decompose] len(x)={len(x)}, period={period}, "
          f"seasonal={seasonal}, trend={trend}, low_pass={low_pass}", flush=True)

    stl = STL(x, period=period, seasonal=seasonal, trend=trend, low_pass=low_pass, robust=robust)
    res = stl.fit()

    params = dict(period=period, seasonal=seasonal, trend=trend, low_pass=low_pass, n=len(x))
    return DecompResult(seasonal=res.seasonal, trend=res.trend, resid=res.resid, params=params)




class STL_decomp():
    def __init__(self, seg_size, channel_nb, data, labels):
        assert len(data.shape)==3, "len(data.shape)!=3"
        self.pattern = None
        self.class_nb = len(np.unique(labels))
        self.seg_size = seg_size
        self.channel_nb = channel_nb
        self.data_array = copy.deepcopy(data)
        self.labels = copy.deepcopy(labels)
        self.data = {}
        for cl in range(self.class_nb): #divide per class
            x0 = np.zeros((0, self.seg_size, self.channel_nb))
            for i, y in enumerate(labels):
                if y==cl:
                    x = np.zeros_like(data[i:i+1])
                    for ch in range(self.channel_nb):
                        x[0,  :, ch] = data[i,:,ch]
                    x0 = np.concatenate([x0, x], axis=0)
            self.data[cl] = x0
        self.STL_extract_pattern()
            
    def STL_extract_pattern(self):
        """
        STL Decomposition of the data
        """
        decomp = None
        stl_decomp = {}
        stl_decomp['S'] = np.zeros((self.class_nb, self.seg_size))
        stl_decomp['T'] = np.zeros((self.class_nb, self.seg_size))
        self.pattern = {}
        self.seas_pattern = {}
        self.decomp_ = {}
        for cl in range(self.class_nb):
            self.seas_pattern[cl] = np.zeros((self.seg_size, self.channel_nb))
            self.pattern[cl] = np.zeros((self.seg_size, self.channel_nb))
            for ch in range(self.channel_nb):
                decomp = decompose(self.data[cl][:,:,ch].reshape(-1), period=self.seg_size)
                self.decomp_[ch] = decomp
                seasonal = decomp.seasonal
                trend = decomp.trend
                stl_decomp['S'][cl] = seasonal[:self.seg_size]
                stl_decomp['T'][cl] = np.mean(trend)
                self.seas_pattern[cl][:, ch] = seasonal[:self.seg_size]
                self.pattern[cl][:, ch] = stl_decomp['T'][cl]+stl_decomp['S'][cl]
            
    def residuals_of(self, data, labels):
        res_labels = copy.deepcopy(labels)
        residuals = copy.deepcopy(data)
        for i, res in enumerate(residuals):
            cl = labels[i]
            residuals[i] = res - self.pattern[cl]
        return residuals, res_labels
    



