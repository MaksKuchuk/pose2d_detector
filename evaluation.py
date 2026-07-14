import numpy as np

def compute_mpjpe(predicted: np.ndarray, target: np.ndarray) -> float:
    errors = np.linalg.norm(predicted - target, axis=-1)
    return float(np.mean(errors))

def procrustes_align(S1: np.ndarray, S2: np.ndarray) -> np.ndarray:
    mu1 = np.mean(S1, axis=0)
    mu2 = np.mean(S2, axis=0)
    X0 = S1 - mu1
    Y0 = S2 - mu2
    
    norm1 = np.linalg.norm(X0)
    norm2 = np.linalg.norm(Y0)
    
    if norm1 == 0 or norm2 == 0:
        return S1
        
    X0 /= norm1
    Y0 /= norm2
    
    A = X0.T @ Y0
    U, s, Vt = np.linalg.svd(A)
    R = U @ Vt
    
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt
        
    traceTA = np.sum(s)
    scale = traceTA * (norm2 / norm1)
    
    return scale * (S1 - mu1) @ R + mu2

def compute_p_mpjpe(predicted: np.ndarray, target: np.ndarray) -> float:
    T, J, _ = target.shape
    aligned_pred = np.zeros_like(predicted)
    for t in range(T):
        aligned_pred[t] = procrustes_align(predicted[t], target[t])
    return compute_mpjpe(aligned_pred, target)