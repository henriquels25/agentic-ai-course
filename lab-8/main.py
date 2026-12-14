"""Run the summer sunglasses campaign agent pipeline."""

from agents.copywriter_agent import copywriter_agent
from agents.graphic_designer_agent import graphic_designer_agent
from agents.market_researcher_agent import market_research_agent
from agents.packaging_agent import packaging_agent


def run_sunglasses_campaign_pipeline(
    output_path: str = "campaign_summary.md",
) -> dict:
    """Run each campaign agent and return its outputs and report path."""
    market_research = market_research_agent()
    print("✅ Market research completed")

    visual = graphic_designer_agent(market_research)
    print("🖼️ Image generated")
    
    campaign_copy = copywriter_agent(
        image_path=visual["image_path"],
        trend_summary=market_research,
    )
    print("💬 Quote created")

    report_path = packaging_agent(
        trend_summary=market_research,
        image_url=visual["image_path"],
        quote=campaign_copy["quote"],
        justification=campaign_copy["justification"],
        output_path=output_path,
    )
    print(f"📦 Report generated: {report_path}")

    return {
        "market_research": market_research,
        "visual": visual,
        "campaign_copy": campaign_copy,
        "report_path": report_path,
    }


def main() -> None:
    """Run the campaign pipeline and print where the report was saved."""
    results = run_sunglasses_campaign_pipeline()
    print(f"Campaign summary saved to {results['report_path']}")


if __name__ == "__main__":
    main()
