"""OOF-only convex log-probability temperature and class intercept calibration."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def apply_probability_calibration(probability, calibration):
    if calibration is None:return np.asarray(probability,dtype=np.float64)
    logits=calibration['inverse_temperature']*np.log(np.clip(probability,1e-8,1))
    logits+=np.asarray(calibration['class_bias'])[None]
    return np.exp(logits-logsumexp(logits,axis=1,keepdims=True))


def fit_probability_calibration(probability,labels,ridge):
    if ridge is None:return None
    p=np.asarray(probability,dtype=np.float64);y=np.asarray(labels,dtype=np.int64)
    x=np.log(np.clip(p,1e-8,1));target=np.eye(p.shape[1])[y]
    n,c=p.shape
    def objective(parameters):
        temperature=parameters[0];bias=parameters[1:]
        scores=temperature*x+bias[None]
        normal=logsumexp(scores,axis=1,keepdims=True)
        q=np.exp(scores-normal);difference=(q-target)/n
        value=float(np.mean(normal.ravel()-scores[np.arange(n),y]))
        value+=ridge*((temperature-1)**2+float(np.sum(bias**2)))
        grad=np.r_[(difference*x).sum()+2*ridge*(temperature-1),
                    difference.sum(0)+2*ridge*bias]
        return value,grad
    initial=np.r_[1.,np.zeros(c)]
    result=minimize(objective,initial,jac=True,method='L-BFGS-B',
        bounds=[(.2,5.)]+[(None,None)]*c,
        options={'ftol':1e-13,'gtol':1e-8,'maxiter':500,'maxls':40})
    if not result.success and np.max(np.abs(result.jac[1:]))>1e-6:
        raise RuntimeError('Probability calibration did not converge')
    bias=result.x[1:]-result.x[1:].mean()
    return {'inverse_temperature':float(result.x[0]),'class_bias':bias.tolist(),
            'ridge':ridge,'training_source':'outer OOF training predictions only',
            'objective':float(result.fun),'status':str(result.message)}
