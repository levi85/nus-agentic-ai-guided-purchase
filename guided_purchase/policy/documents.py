"""Synthetic procurement manual for a FICTIONAL agency. Replace with your real manual.

Section ids (PM-n) are what policy_citations in ModeDecision refer to.
"""

POLICY_ID = "EXAMPLE-PROC-MANUAL"
VERSION = "0.1-illustrative"

POLICY_SECTIONS: list[dict[str, str]] = [
    {
        "section": "PM-1",
        "title": "Purpose and scope",
        "text": "This manual applies to all purchases of goods, services and works funded by the agency. "
        "Officers must select the procurement mode by the estimated total value of the requirement, "
        "before any supplier is approached. The advisor tool provides guidance only; the procurement "
        "officer and approving authority remain accountable for the final decision.",
    },
    {
        "section": "PM-2",
        "title": "Small Value Purchase",
        "text": "Where the estimated total value does not exceed S$10,000, the officer may make a Small Value "
        "Purchase directly from a suitable supplier. One written quote is sufficient. Officers should "
        "rotate suppliers where practical and must obtain value for money. Payment may be by corporate card "
        "or purchase order.",
    },
    {
        "section": "PM-3",
        "title": "Quotation",
        "text": "Where the estimated total value exceeds S$10,000 and does not exceed S$100,000, the officer must "
        "invite quotations through an open Invitation to Quote, allowing at least seven working days. "
        "Evaluation criteria must be stated in the invitation. Award is approved by the head of department.",
    },
    {
        "section": "PM-4",
        "title": "Tender",
        "text": "Where the estimated total value exceeds S$100,000, the officer must conduct an open Invitation to "
        "Tender with a minimum of fourteen days for submissions. A tender evaluation committee of at least "
        "three members evaluates bids, and the tender board approves the award.",
    },
    {
        "section": "PM-5",
        "title": "Limited Procurement",
        "text": "Limited Procurement (direct award without competition) above the Small Value Purchase limit is "
        "allowed only with documented justification, such as a sole source of proprietary goods, genuine "
        "emergency, or compatibility with existing equipment. Prior written approval from the approving "
        "authority is mandatory and the justification must be filed with the procurement record.",
    },
    {
        "section": "PM-6",
        "title": "Estimating the procurement value",
        "text": "The estimated value is the total amount payable over the whole contract period, including options, "
        "maintenance and all quantities. Use recent catalogue or market prices; when uncertain, estimate "
        "conservatively. If no reasonable estimate can be made, treat the requirement as a Tender until a "
        "value is established.",
    },
    {
        "section": "PM-7",
        "title": "Anti-splitting and aggregation",
        "text": "Requirements must not be split to bring the value below a threshold. Purchases of the same or "
        "similar items within a twelve-month period should be aggregated, and the mode chosen on the "
        "aggregated value. Suspected splitting must be referred to the approving authority.",
    },
]
