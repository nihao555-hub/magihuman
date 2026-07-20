"""启动显存识别与本地/云端自动适配（PRD 第 2 节，HW-001~006）。

规则：
    <8GB 或无独显    → 重负载步骤（TTS/对口型）走云端付费接口
    ≥8GB             → 默认本地免费，快速档
    ≥18GB            → 可启用本地高清档对口型
    检测失败/驱动异常 → 按无显卡处理，走云端，给出可理解提示

各步骤可独立适配（HW-004）；用户可用环境变量手动覆盖（HW-005）：
    FORCE_LOCAL_STEPS=tts,lipsync   强制指定步骤本地
    FORCE_CLOUD_STEPS=lipsync       强制指定步骤云端
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field

VRAM_CLOUD_THRESHOLD = 8.0   # <8GB 走云端（HW-002）
VRAM_HD_THRESHOLD = 18.0     # ≥18GB 本地高清档

# 各步骤本地运行所需显存下限（GB）；0 表示 CPU 即可
_STEP_MIN_VRAM = {
    "asr": 0.0,          # FunASR CPU 可跑
    "tts": 8.0,          # 本地 TTS（CosyVoice3 GPU）；<8GB 用云端或 CPU 慢速
    "lipsync_fast": 8.0,   # 快速档（MuseTalk 级别）
    "lipsync_hd": 18.0,    # 高清档（LatentSync 1.6 级别）
    "lipsync_sota": 36.0,  # LipForcing 14B
    "cover": 0.0,        # 关键帧 + 程序化排版，CPU 即可
    "subtitle": 0.0,
    "export": 0.0,
}


@dataclass
class GpuInfo:
    name: str | None
    vram_gb: float | None
    ok: bool                      # 检测是否成功
    error: str | None = None

    @property
    def tier(self) -> str:
        if not self.ok or self.vram_gb is None:
            return "cloud"
        if self.vram_gb >= VRAM_HD_THRESHOLD:
            return "local-hd"
        if self.vram_gb >= VRAM_CLOUD_THRESHOLD:
            return "local-fast"
        return "cloud"


@dataclass
class StepPlan:
    step: str
    place: str          # local | cloud
    reason: str
    forced: bool = False


@dataclass
class HardwarePlan:
    gpu: GpuInfo
    steps: list[StepPlan] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "gpu": {
                "name": self.gpu.name,
                "vram_gb": self.gpu.vram_gb,
                "detected": self.gpu.ok,
                "error": self.gpu.error,
                "tier": self.gpu.tier,
            },
            "free_local_mode": self.gpu.tier.startswith("local"),
            "steps": [
                {
                    "step": s.step,
                    "place": s.place,
                    "reason": s.reason,
                    "forced": s.forced,
                }
                for s in self.steps
            ],
        }


def detect_gpu() -> GpuInfo:
    """HW-001：识别 GPU 型号与显存；HW-006：失败时按云端处理并给出提示。"""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return GpuInfo(
                None, None, False,
                error="显卡驱动异常或未安装 NVIDIA 驱动，将使用云端接口（付费）",
            )
        best_name, best_vram = None, 0.0
        for line in proc.stdout.splitlines():
            if not line.strip():
                continue
            name, mem = line.rsplit(",", 1)
            vram = float(mem.strip()) / 1024
            if vram > best_vram:
                best_name, best_vram = name.strip(), vram
        if best_name is None:
            return GpuInfo(
                None, None, False,
                error="未检测到独立显卡，将使用云端接口（付费）",
            )
        return GpuInfo(best_name, round(best_vram, 2), True)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        return GpuInfo(
            None, None, False,
            error=f"显卡检测失败（{e}），按无显卡处理，使用云端接口",
        )


def _forced_steps(env_key: str) -> set[str]:
    raw = os.environ.get(env_key, "")
    return {s.strip().lower() for s in raw.split(",") if s.strip()}


def plan_steps(gpu: GpuInfo | None = None) -> HardwarePlan:
    """按显存为每个步骤决定本地/云端（HW-002~005）。"""
    gpu = gpu or detect_gpu()
    force_local = _forced_steps("FORCE_LOCAL_STEPS")
    force_cloud = _forced_steps("FORCE_CLOUD_STEPS")
    vram = gpu.vram_gb if gpu.ok and gpu.vram_gb else 0.0

    plan = HardwarePlan(gpu=gpu)
    for step, need in _STEP_MIN_VRAM.items():
        base = step.split("_")[0]
        if base in force_local or step in force_local:
            plan.steps.append(StepPlan(step, "local", "用户强制本地", True))
            continue
        if base in force_cloud or step in force_cloud:
            plan.steps.append(
                StepPlan(step, "cloud", "用户强制云端（付费）", True)
            )
            continue
        if need == 0.0:
            plan.steps.append(StepPlan(step, "local", "CPU 即可，本地免费"))
        elif vram >= need:
            plan.steps.append(
                StepPlan(step, "local", f"显存 {vram:.0f}GB ≥ {need:.0f}GB，本地免费")
            )
        else:
            plan.steps.append(
                StepPlan(
                    step, "cloud",
                    f"显存不足（需 {need:.0f}GB，实际 {vram:.0f}GB），自动切云端付费接口",
                )
            )
    return plan


def main() -> int:
    import json

    plan = plan_steps()
    print(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
