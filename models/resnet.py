from typing import Callable, Optional, Type, List
import torch
import torch.nn as nn


# -------------------------
# Utilidades de convolución
# -------------------------
def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """Conv 3×3 con padding=1, sin bias (BN lo compensa)."""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """Conv 1×1 para proyección en atajos (ajustar canales/stride)."""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


# -------------------------
# Bloque residual "básico"
# -------------------------
class BasicBlock(nn.Module):
    """
    Estructura:
        Conv3x3 → BN → ReLU → Conv3x3 → BN → (Suma con atajo) → ReLU
    Donde el atajo (identity) puede incluir una proyección 1×1 si cambia
    la resolución (stride > 1) o el número de canales.
    """
    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1   = norm_layer(planes)
        self.relu  = nn.ReLU(inplace=True)

        self.conv2 = conv3x3(planes, planes)
        self.bn2   = norm_layer(planes)

        self.downsample = downsample  # Proyección para el atajo, si aplica

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x  # Atajo

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # Alinear dimensiones del atajo si cambió stride o # de canales
        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)
        return out


# -----------
# ResNet base
# -----------
class ResNet(nn.Module):
    """
    Constructor general de ResNet con BasicBlock y configuración [2,2,2,2].
    Parámetros clave:
        - small_input=True: conv1=3×3 s=1 y sin MaxPool (mejor para 64–224 px).
        - small_input=False: conv1=7×7 s=2 + MaxPool (clásico de ResNet).
    """
    def __init__(
        self,
        block: Type[BasicBlock],
        layers: List[int],
        num_classes: int = 50,
        in_channels: int = 1,
        small_input: bool = True,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64

        # Capa inicial: variante "small_input" recomendada para espectrogramas
        if small_input:
            # Preserva más detalle inicial (sin MaxPool temprano)
            self.conv1   = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.maxpool = nn.Identity()
        else:
            # Estilo ResNet clásico para entradas grandes
            self.conv1   = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.bn1  = norm_layer(64)
        self.relu = nn.ReLU(inplace=True)

        # Stages: [64, 128, 256, 512] con [2, 2, 2, 2] bloques
        self.layer1 = self._make_layer(block,  64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # Cabeza de clasificación
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # Global Average Pooling
        self.fc      = nn.Linear(512 * block.expansion, num_classes)

        # Inicialización recomendada para ReLU/BN
        self._init_weights()

    def _make_layer(self, block: Type[BasicBlock], planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        """
        Crea un stage con 'blocks' bloques. El primer bloque puede hacer downsample
        (stride=2) para reducir resolución y duplicar canales.
        """
        norm_layer = self._norm_layer
        downsample = None

        # Si cambia resolución o # de canales, proyectamos el atajo (1×1)
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, norm_layer=norm_layer))

        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        """Inicialización Kaiming para conv; constantes para BN; normal para FC."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Entrada → conv1 → BN → ReLU → (posible MaxPool/Identity)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Stages residuales
        x = self.layer1(x)  # 64
        x = self.layer2(x)  # 128
        x = self.layer3(x)  # 256
        x = self.layer4(x)  # 512

        # Cabeza
        x = self.avgpool(x)           # (B, 512, 1, 1)
        x = torch.flatten(x, 1)       # (B, 512)
        x = self.fc(x)                # (B, num_classes)
        return x


# -------------------------
# Fábrica de ResNet-18
# -------------------------
def resnet18_audio(num_classes: int = 50, in_channels: int = 1, small_input: bool = True) -> ResNet:
    """
    Retorna una ResNet-18 lista para espectrogramas:
        - num_classes: # de clases del dataset (ESC-50 → 50)
        - in_channels: 1 para grises; 3 si usas RGB (replicar canal)
        - small_input: True recomendado para ~128–224 px
    """
    return ResNet(
        block=BasicBlock,
        layers=[2, 2, 2, 2],
        num_classes=num_classes,
        in_channels=in_channels,
        small_input=small_input,
    )