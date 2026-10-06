from dataclasses import dataclass


@dataclass(frozen=True)
class NetworkConfig:
    width: int = 256
    hidden: int = 512
    dropout: float = 0.4
    loss: str = 'cross_entropy'
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 512
    epochs: int = 60
    patience: int = 10

    def __post_init__(self):
        if self.loss not in ('cross_entropy', 'brier'):
            raise ValueError('Unknown training loss')
        if min(self.width, self.hidden, self.batch_size, self.epochs, self.patience) < 1:
            raise ValueError('Network dimensions and iteration limits must be positive')
        if not 0 <= self.dropout < 1 or self.lr <= 0 or self.weight_decay < 0:
            raise ValueError('Invalid network configuration')


@dataclass(frozen=True)
class ResidualConfig:
    beta: float = 0.0
    ridge: float = 0.01
    calibration_loss: str = 'brier'
    rho_min: float = 0.03
    rank_rtol: float = 1e-10

    def __post_init__(self):
        if self.beta < 0 or self.ridge <= 0:
            raise ValueError('beta >= 0 and function-space ridge > 0 are required')
        if not 0 < self.rank_rtol < 1e-4:
            raise ValueError('rank_rtol must lie in (0,1e-4)')
        if not 0 < self.rho_min < 1:
            raise ValueError('rho_min must lie in (0,1)')
        if self.calibration_loss not in ('brier', 'nll'):
            raise ValueError('Unknown calibration loss')
