"""端到端实测：用真实 ModelGateway + SpecialistAgent 跑眼科分析。

验证修复后（温度0.6 + repeat_penalty1.5 + specialty默认值）3b 能否稳定输出。
"""
import asyncio
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\lenovo\PycharmProjects\smart_hospital")
sys.path.insert(0, str(ROOT / "backend"))

from app.agents.specialist import SpecialistAgent  # noqa: E402
from app.config.agent_config import get_specialty  # noqa: E402
from app.models.gateway import get_gateway  # noqa: E402
from app.schemas.agent_io import SpecialistRequest  # noqa: E402
from app.schemas.symptom import SymptomProfile  # noqa: E402


async def main() -> None:
    spec = get_specialty("ophthalmology")
    agent = SpecialistAgent(spec)
    req = SpecialistRequest(
        session_id="test",
        trace_id="test",
        symptom=SymptomProfile(
            body_part="右眼",
            symptoms=["眼红", "瘙痒", "分泌物"],
            duration="三四天",
            time_pattern="早晨明显",
            raw_text="右眼红痒三四天，早上分泌物多，没有视力下降",
        ),
    )
    result = await agent.analyze(req)
    lines = [
        "status=" + result.status,
        "specialty=" + result.specialty,
        "specialty_name=" + result.specialty_name,
        "urgency=" + str(result.urgency),
        "model=" + result.model,
        "symptoms_summary=" + result.symptoms_summary,
        "possible_directions=" + repr(result.possible_directions),
        "supporting_symptoms=" + repr(result.supporting_symptoms),
        "uncertainties=" + repr(result.uncertainties),
        "suggested_info=" + repr(result.suggested_info),
        "suggested_exams=" + repr(result.suggested_exams),
        "error=" + result.error,
    ]
    Path(r"C:\Users\lenovo\PycharmProjects\smart_hospital\logs\e2e_test.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print("done")


if __name__ == "__main__":
    asyncio.run(main())
