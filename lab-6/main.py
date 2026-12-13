"""Run the research agent and evaluate its source links."""

from research_agent import find_references
from utils import evaluate_research_domains

# list of preferred domains for Tavily results
TOP_DOMAINS = {
    # General reference / institutions / publishers
    "wikipedia.org", "nature.com", "science.org", "sciencemag.org", "cell.com",
    "mit.edu", "stanford.edu", "harvard.edu", "nasa.gov", "noaa.gov", "europa.eu",

    # CS/AI venues & indexes
    "arxiv.org", "acm.org", "ieee.org", "neurips.cc", "icml.cc", "openreview.net",

    # Other reputable outlets
    "elifesciences.org", "pnas.org", "jmlr.org", "springer.com", "sciencedirect.com",

    # Extra domains (case-specific additions)
    "pbs.org", "nova.edu", "nvcc.edu", "cccco.edu",

    # Well known programming sites
    "codecademy.com", "datacamp.com"
}

def main() -> None:
    research_task = "Find 10 recent papers about recent developments in black hole science. All references MUST contain the link"

    references_found = find_references(research_task)
    passed, evaluation = evaluate_research_domains(TOP_DOMAINS, references_found)

    print("Research results\n================")
    print(references_found)

    print("\nSource evaluation\n=================")
    print(f"Status: {'PASS' if passed else 'FAIL'}")
    print(f"Approved sources: {evaluation['approved']} of {evaluation['total']}")
    print(f"Approved ratio: {evaluation['ratio']:.0%}")
    print(f"Required ratio: {evaluation.get('min_ratio', 0.4):.0%}")

    if evaluation["total"] == 0:
        print(evaluation.get("note", "No source links were found."))
    else:
        print("\nSources:")
        for source in evaluation["details"]:
            status = "approved" if source["approved"] else "not approved"
            print(f"- {source['host'] or 'unknown domain'}: {status}")
            print(f"  {source['url']}")


if __name__ == "__main__":
    main()
