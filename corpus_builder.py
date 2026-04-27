"""
Document corpus generator — creates 700+ synthetic support documents
across policy, technical, workflow, legal, and onboarding categories.
Run once to populate data/documents/ before building the FAISS index.
"""

import json
import os
import random
from pathlib import Path

random.seed(42)

CATEGORIES = {
    "policy": {
        "topics": [
            ("Refund Policy", "Customers may request refunds within 30 days of purchase. Enterprise accounts are eligible for pro-rated refunds based on unused subscription time. Refunds are processed within 5-7 business days to the original payment method. Partial refunds may be issued for accounts downgraded mid-cycle."),
            ("Data Retention Policy", "User data is retained for 7 years for compliance purposes. Personal data subject to GDPR requests will be deleted within 30 days. Backups are retained for 90 days. Audit logs are immutable and retained for 5 years."),
            ("SLA Tier Definitions", "Platinum SLA guarantees 99.99% uptime with 15-minute response time. Gold SLA guarantees 99.9% uptime with 1-hour response time. Silver SLA guarantees 99.5% uptime with 4-hour response time. All tiers include 24/7 monitoring."),
            ("Acceptable Use Policy", "Users may not use the platform for illegal activities, spam, or harassment. Automated scraping requires written approval. API rate limits apply per account tier. Violations may result in immediate account suspension."),
            ("Password & Access Policy", "Passwords must be at least 12 characters with uppercase, lowercase, number, and symbol. MFA is required for all admin accounts. Passwords must be rotated every 90 days. SSO is available for Enterprise plans."),
            ("Billing & Invoice Policy", "Invoices are generated on the 1st of each month. Net-30 payment terms apply to Enterprise accounts. Auto-renewal occurs 7 days before subscription expiry. Late payments incur a 1.5% monthly fee."),
            ("Privacy Policy Summary", "We collect usage data, device identifiers, and account information. Data is never sold to third parties. Analytics data is anonymized after 24 months. Users may request data export at any time via the settings panel."),
            ("Cookie Policy", "We use essential, functional, analytics, and marketing cookies. Users may opt out of non-essential cookies via the consent banner. Cookie preferences are stored for 12 months. Third-party cookies are limited to verified analytics partners."),
        ]
    },
    "technical": {
        "topics": [
            ("API Rate Limiting", "The REST API enforces rate limits per API key. Free tier: 100 req/min. Pro: 1,000 req/min. Enterprise: 10,000 req/min. Rate limit headers are included in every response: X-RateLimit-Limit, X-RateLimit-Remaining, X-RateLimit-Reset. Exceeding limits returns HTTP 429."),
            ("Webhook Configuration", "Webhooks deliver real-time event notifications via HTTP POST to your endpoint. Supported events: user.created, subscription.updated, invoice.paid, error.critical. Webhook payloads are signed with HMAC-SHA256. Retry policy: 3 attempts with exponential backoff."),
            ("OAuth 2.0 Integration", "We support OAuth 2.0 Authorization Code flow with PKCE. Scopes available: read, write, admin. Access tokens expire after 1 hour. Refresh tokens are valid for 30 days. Token revocation endpoint is available at /oauth/revoke."),
            ("Error Code Reference", "4xx errors indicate client-side issues. 400: bad request — check payload format. 401: unauthorized — verify API key. 403: forbidden — insufficient permissions. 404: resource not found. 429: rate limit exceeded. 5xx errors indicate server-side issues — contact support."),
            ("Database Backup Procedures", "Automated backups run every 6 hours. Full backups are taken weekly on Sundays at 02:00 UTC. Point-in-time recovery is available for the last 35 days on Enterprise plans. Backup encryption uses AES-256. Restoration requests are fulfilled within 4 hours."),
            ("Load Balancer Configuration", "Traffic is distributed across 3 availability zones using round-robin with health checks. Sticky sessions are supported via cookie-based affinity. Health check interval: 30 seconds. Unhealthy threshold: 3 consecutive failures. SSL termination occurs at the load balancer."),
            ("Caching Architecture", "We use a two-tier caching strategy: in-memory Redis (TTL 5min) and CDN edge caching (TTL 1hr). Cache invalidation is event-driven via pub/sub. Cache-Control headers are set per resource type. Purge API available for Enterprise accounts."),
            ("SDK Installation Guide", "Install the Node.js SDK: npm install @company/sdk. Python SDK: pip install company-sdk. Java SDK via Maven: add dependency com.company:sdk:2.1.0. All SDKs require an API key set in the COMPANY_API_KEY environment variable. Full examples at docs.company.com/quickstart."),
        ]
    },
    "workflow": {
        "topics": [
            ("P1 Incident Escalation", "P1 incidents impact all customers or cause data loss. Immediate steps: 1) Page on-call engineer via PagerDuty. 2) Open war-room Slack channel #incident-YYYY-MM-DD. 3) Notify VP Engineering within 15 minutes. 4) Post status page update within 30 minutes. 5) Customer communication within 1 hour."),
            ("Ticket Routing Logic", "Tickets tagged 'billing' route to the Finance queue. 'Technical' tags route to Tier-2 Engineering. 'Legal' tags route to the Legal team. Untagged tickets default to Tier-1 Support. SLA timers start on ticket creation. Escalation triggers at 80% of SLA window."),
            ("New Agent Onboarding Checklist", "Week 1: Complete compliance training, set up tools (Zendesk, Slack, VPN), shadow 3 senior agents. Week 2: Handle tickets with supervisor review. Week 3: Independent tier-1 tickets. Week 4: Certification assessment. Tools access is provisioned on Day 1 by IT."),
            ("Customer Escalation Workflow", "Step 1: Agent attempts resolution within 2 contacts. Step 2: If unresolved, escalate to Senior Agent. Step 3: Senior Agent has 24hr to resolve. Step 4: Unresolved issues escalate to Team Lead. Step 5: Customer Success Manager contacts customer directly. Document all escalations in the CRM."),
            ("Change Management Process", "All production changes require a Change Request (CR). Minor changes: 24hr notice. Major changes: 72hr notice. Emergency changes: post-hoc CR within 4hr. CR approval requires: Engineering Lead + QA Lead + Product Manager. Rollback plan must be documented before deployment."),
            ("QA Testing Protocol", "Unit tests must cover 80% of code paths. Integration tests run on every PR. Load testing required before major releases. UAT sign-off from Product required. Regression suite runs nightly. Test failures block deployment. QA sign-off documented in JIRA before release."),
            ("Refund Processing Workflow", "Agent verifies customer eligibility in billing portal. Check subscription age and refund history. Amounts under $500: agent can approve. $500-$2000: Team Lead approval required. Over $2000: Finance team approval. Process refund in Stripe dashboard. Send confirmation email within 2hr of approval."),
            ("Account Suspension Process", "Automatic suspension triggers: 3 failed payments, AUP violation flagged by system, fraud detection alert. Manual suspension: requires Team Lead approval + documented reason. Customer notified via email immediately. 30-day grace period for payment issues. Data preserved for 90 days post-suspension."),
        ]
    },
    "legal": {
        "topics": [
            ("Enterprise Agreement Terms", "Enterprise agreements have a minimum 12-month term. Auto-renewal requires 60-day written notice to cancel. Pricing is locked for the contract duration with 5% annual cap on increases. Custom SLAs and DPAs are available. Governing law is Delaware. Disputes resolved via binding arbitration."),
            ("Data Processing Addendum", "The DPA governs processing of personal data under GDPR, CCPA, and applicable laws. We act as a Data Processor; customer is the Data Controller. Sub-processors are listed at company.com/sub-processors. We maintain SCCs for international transfers. Audit rights granted annually with 30-day notice."),
            ("Intellectual Property Rights", "All platform IP belongs to the company. Customer retains ownership of their data. License granted to use the platform per subscription terms. No reverse engineering or competitive benchmarking permitted. Open-source components are listed in the OSS disclosure document."),
            ("Liability Limitations", "Total liability is capped at 12 months of fees paid. Consequential, indirect, and punitive damages are excluded. Exceptions: gross negligence, willful misconduct, death/personal injury, data breach caused by our negligence. Insurance certificates available on request."),
            ("NDA Standard Terms", "NDAs have a 3-year term from the disclosure date. Mutual NDAs available for partnership discussions. Confidential information excludes: publicly known info, independently developed info, info received from third parties. Permitted disclosures: legal requirements with prior written notice."),
        ]
    },
    "onboarding": {
        "topics": [
            ("Account Setup Guide", "After sign-up, verify your email within 24 hours. Complete the organization profile in Settings > Company. Add team members via Settings > Users. Set up SSO under Settings > Security. Configure notification preferences. Complete the interactive product tour (15 min). Schedule your onboarding call with Customer Success."),
            ("Integration Setup Checklist", "Step 1: Generate API key in Settings > API. Step 2: Install SDK for your language. Step 3: Configure webhook endpoint. Step 4: Test with sandbox environment. Step 5: Enable production mode. Step 6: Set up monitoring alerts. Step 7: Review rate limit tiers. Support available at support@company.com."),
            ("Team Permissions Guide", "Roles: Owner (full access), Admin (manage users & billing), Member (standard access), Viewer (read-only). Permissions are inherited from roles. Custom roles available on Enterprise plans. Audit log tracks all permission changes. Two Owners required per account for redundancy."),
            ("Billing Setup Instructions", "Add payment method: Settings > Billing > Payment Methods. Supports: Visa, Mastercard, ACH (US), SEPA (EU), wire transfer (Enterprise). Billing contact set separately from account owner. Invoices emailed on the 1st. Download PDF invoices from the billing portal. PO numbers supported on Enterprise invoices."),
        ]
    }
}


def generate_document(category: str, title: str, content: str, doc_id: int) -> dict:
    """Generate a document record with metadata."""
    variations = [
        f"{content} This policy is reviewed annually and updated as needed.",
        f"{content} For questions, contact the relevant department.",
        f"{content} Exceptions require written approval from management.",
        f"{content} This supersedes all previous versions of this document.",
        f"{content} Compliance is mandatory for all employees and contractors.",
    ]
    full_content = random.choice(variations)

    return {
        "id": f"doc_{doc_id:04d}",
        "title": title,
        "category": category,
        "content": full_content,
        "word_count": len(full_content.split()),
        "version": f"v{random.randint(1,4)}.{random.randint(0,9)}",
        "last_updated": f"2024-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
        "tags": _generate_tags(category, title),
    }


def _generate_tags(category: str, title: str) -> list:
    base_tags = {
        "policy": ["policy", "compliance", "guidelines"],
        "technical": ["technical", "engineering", "api"],
        "workflow": ["process", "workflow", "sop"],
        "legal": ["legal", "contracts", "compliance"],
        "onboarding": ["onboarding", "setup", "guide"],
    }
    tags = base_tags.get(category, []).copy()
    title_words = [w.lower() for w in title.split() if len(w) > 4]
    tags.extend(title_words[:2])
    return list(set(tags))


def build_corpus(output_dir: str, target_count: int = 712):
    """Generate the full document corpus."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    documents = []
    doc_id = 1

    # Generate base documents
    for category, data in CATEGORIES.items():
        for title, content in data["topics"]:
            documents.append(generate_document(category, title, content, doc_id))
            doc_id += 1

    # Expand to target count with variations
    base_docs = documents.copy()
    while len(documents) < target_count:
        base = random.choice(base_docs)
        variant_title = base["title"] + f" — Addendum {doc_id - len(base_docs)}"
        doc = generate_document(base["category"], variant_title, base["content"], doc_id)
        documents.append(doc)
        doc_id += 1

    # Save corpus
    corpus_path = os.path.join(output_dir, "corpus.json")
    with open(corpus_path, "w") as f:
        json.dump(documents, f, indent=2)

    print(f"Generated {len(documents)} documents → {corpus_path}")

    # Save category breakdown
    from collections import Counter
    cats = Counter(d["category"] for d in documents)
    print("\nCategory breakdown:")
    for cat, count in sorted(cats.items()):
        print(f"  {cat:12s}: {count} documents")

    return documents


if __name__ == "__main__":
    docs = build_corpus("data/documents")
