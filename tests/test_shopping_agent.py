from agents.shopping_agent import ShoppingAgent
from services.product_search import SearchProviderError


class NoopReviewService:
    def fetch_many(self, products):
        return []


class NoopDetector:
    def analyze_batch(self, reviews):
        raise AssertionError("Review detector should not run in this test")


class OpenCategorySearchService:
    def __init__(self):
        self.calls = []

    def search(self, query, *, category=None):
        self.calls.append((query, category))
        return [
            {
                "title": "Noise ColorFit Smartwatch AMOLED GPS",
                "source": "Amazon.in",
                "price": "₹6,999",
                "rating": 4.4,
                "reviews": 1200,
            },
            {
                "title": "Smartwatch Replacement Charging Cable",
                "source": "Amazon.in",
                "price": "₹499",
                "rating": 4.5,
                "reviews": 300,
            },
        ]


def _agent(search_service):
    return ShoppingAgent(
        search_service=search_service,
        review_service=NoopReviewService(),
        detector=NoopDetector(),
    )


def test_agent_runs_bounded_tools_and_blocks_accessory_buy():
    search = OpenCategorySearchService()

    result = _agent(search).run(
        "smartwatch under 10000",
        include_links=False,
        include_review_shadow=False,
    )

    assert result["status"] == "COMPLETED"
    assert search.calls == [("smartwatch under 10000", None)]
    assert [step["stage"] for step in result["trace"]] == [
        "UNDERSTAND",
        "AI_PLAN",
        "SEARCH",
        "ANALYZE",
        "REVIEW",
        "EXPLAIN",
        "FINALIZE",
    ]
    assert result["trace"][4]["status"] == "SKIPPED"
    accessory = next(
        item
        for item in result["products"]
        if item["generic_relevance"]["status"] == "IRRELEVANT"
    )
    assert accessory["prediction"] == "AVOID"


def test_agent_stops_vague_query_before_provider_call():
    class FailIfSearched:
        def search(self, query, *, category=None):
            raise AssertionError("Vague query must not call the provider")

    result = _agent(FailIfSearched()).run(
        "best gift under 5000",
        include_links=False,
        include_review_shadow=False,
    )

    assert result["status"] == "NEEDS_CLARIFICATION"
    assert result["products"] == []
    assert result["clarification_question"]
    assert [step["stage"] for step in result["trace"]] == [
        "UNDERSTAND",
        "AI_PLAN",
        "GUARD",
    ]


def test_agent_retries_brand_preserving_fallback_and_never_returns_other_brands():
    class BrandSearch:
        def __init__(self):
            self.calls = []

        def search(self, query, *, category=None):
            self.calls.append((query, category))
            if len(self.calls) == 1:
                return [{
                    "title": "Adidas Originals T-Shirt",
                    "source": "Store",
                    "price": "₹1,814",
                    "rating": 4.7,
                    "reviews": 500,
                }]
            return [
                {
                    "title": "U.S. Polo Assn. Men Solid Polo T-Shirt",
                    "source": "Myntra",
                    "price": "₹1,299",
                    "rating": 4.5,
                    "reviews": 200,
                },
                {
                    "title": "H&M Regular Fit T-Shirt",
                    "source": "Myntra",
                    "price": "₹1,049",
                    "rating": 4.7,
                    "reviews": 1000,
                },
            ]

    search = BrandSearch()
    result = _agent(search).run(
        "US POLO t-shirt under 5000",
        include_links=False,
        include_review_shadow=False,
    )

    assert result["status"] == "COMPLETED"
    assert len(search.calls) == 2
    assert search.calls[0][0] == '"US POLO" t-shirt under 5000'
    assert '"us polo"' in search.calls[1][0].casefold()
    assert [item["title"] for item in result["products"]] == [
        "U.S. Polo Assn. Men Solid Polo T-Shirt"
    ]


def test_groq_plan_can_rescue_vague_query_without_overriding_ranking():
    class PlannedSearch:
        def __init__(self):
            self.calls = []

        def search(self, query, *, category=None):
            self.calls.append((query, category))
            return [
                {
                    "title": "Nike Kids Running Shoes",
                    "source": "Amazon.in",
                    "price": "₹3,999",
                    "rating": 4.5,
                    "reviews": 900,
                }
            ]

    class FakeGroq:
        def plan_query(self, query, interpretation):
            return {
                "status": "GENERATED",
                "model": "openai/gpt-oss-120b",
                "product_subject": "running shoes",
                "brand": "",
                "search_query": "kids running shoes",
                "needs_clarification": False,
                "clarification_question": "",
                "confidence": 0.9,
                "budget_min": 0,
                "budget_max": 5000,
                "ranking_preference": "QUALITY",
            }

        def explain_results(self, query, interpretation, products):
            return {
                "status": "GENERATED",
                "model": "openai/gpt-oss-120b",
                "headline": "Safe option mila",
                "explanation": "Ranking deterministic evidence se bani hai.",
                "caution": "Merchant page verify karein.",
            }

    search = PlannedSearch()
    agent = ShoppingAgent(
        search_service=search,
        review_service=NoopReviewService(),
        detector=NoopDetector(),
        groq_assistant=FakeGroq(),
    )

    result = agent.run(
        "best item under 5000",
        include_links=False,
        include_review_shadow=False,
        use_ai_assistant=True,
    )

    assert result["status"] == "COMPLETED"
    assert search.calls == [("kids running shoes under 5000", None)]
    assert result["interpreted_query"]["subject_detection"] == "OPEN"
    assert result["interpreted_query"]["budget_max"] == 5000
    assert result["interpreted_query"]["ranking_preference"] == "QUALITY"
    assert result["interpreted_query"]["assumptions"] == [
        "Groq planner ne 'running shoes' product subject identify kiya"
    ]
    assert result["products"][0]["generic_relevance"]["status"] == "RELEVANT"
    assert result["ai_explanation"]["status"] == "GENERATED"
    assert next(
        step for step in result["trace"] if step["stage"] == "EXPLAIN"
    )["status"] == "COMPLETED"


def test_ai_corrects_every_exact_query_without_replacing_deterministic_category():
    class ExactSearch:
        def __init__(self):
            self.calls = []

        def search(self, query, *, category=None):
            self.calls.append((query, category))
            return [{
                "title": "Cotton T-Shirt",
                "source": "Store",
                "price": "₹999",
                "rating": 4.4,
                "reviews": 100,
            }]

    class ExactGroq:
        def __init__(self):
            self.plan_calls = 0

        def plan_query(self, query, interpretation):
            self.plan_calls += 1
            return {
                "status": "GENERATED",
                "model": "test-model",
                "product_subject": "cotton t-shirt",
                "brand": "",
                "search_query": "cotton t-shirt under 2000",
                "needs_clarification": False,
                "clarification_question": "",
                "confidence": 0.95,
                "budget_min": 0,
                "budget_max": 2000,
                "ranking_preference": "QUALITY",
            }

        def explain_results(self, query, interpretation, products):
            return {"status": "DISABLED", "reason": "test"}

    search = ExactSearch()
    groq = ExactGroq()
    agent = ShoppingAgent(
        search_service=search,
        review_service=NoopReviewService(),
        detector=NoopDetector(),
        groq_assistant=groq,
    )

    result = agent.run(
        "best quality t-shirt under 2000",
        include_links=False,
        include_review_shadow=False,
        use_ai_assistant=True,
    )

    assert groq.plan_calls == 1
    assert search.calls == [("cotton t-shirt under 2000", "tshirt")]
    assert result["interpreted_query"]["category"] == "tshirt"
    assert result["interpreted_query"]["subject_detection"] == "SCHEMA"


def test_ai_cannot_replace_an_explicit_brand():
    class BrandSearch:
        def __init__(self):
            self.calls = []

        def search(self, query, *, category=None):
            self.calls.append((query, category))
            return [{
                "title": "Nike Revolution Running Shoes",
                "source": "Store",
                "price": "₹3,999",
                "rating": 4.4,
                "reviews": 100,
            }]

    class WrongBrandGroq:
        def plan_query(self, query, interpretation):
            return {
                "status": "GENERATED",
                "model": "test-model",
                "product_subject": "running shoes",
                "brand": "Adidas",
                "search_query": "Adidas running shoes under 5000",
                "needs_clarification": False,
                "clarification_question": "",
                "confidence": 0.99,
                "budget_min": 0,
                "budget_max": 5000,
                "ranking_preference": "QUALITY",
            }

        def explain_results(self, query, interpretation, products):
            return {"status": "DISABLED", "reason": "test"}

    search = BrandSearch()
    agent = ShoppingAgent(
        search_service=search,
        review_service=NoopReviewService(),
        detector=NoopDetector(),
        groq_assistant=WrongBrandGroq(),
    )
    result = agent.run(
        "Nike shoes under 5000",
        include_links=False,
        include_review_shadow=False,
        use_ai_assistant=True,
    )

    assert search.calls[0][0].casefold().startswith('"nike"')
    assert "adidas" not in search.calls[0][0].casefold()
    assert result["interpreted_query"]["brand"] == "NIKE"
    assert [product["title"] for product in result["products"]] == [
        "Nike Revolution Running Shoes"
    ]
    assert next(step for step in result["trace"] if step["stage"] == "GUARD")[
        "status"
    ] == "DEGRADED"


def test_ai_detects_grounded_brand_after_category_and_filters_other_brands():
    class BrandSearch:
        def __init__(self):
            self.calls = []

        def search(self, query, *, category=None):
            self.calls.append((query, category))
            return [
                {
                    "title": "U.S. Polo Assn. Cotton T-Shirt",
                    "source": "Store",
                    "price": "₹1,299",
                    "rating": 4.5,
                    "reviews": 200,
                },
                {
                    "title": "H&M Regular Fit T-Shirt",
                    "source": "Store",
                    "price": "₹1,049",
                    "rating": 4.7,
                    "reviews": 1000,
                },
            ]

    class BrandGroq:
        def plan_query(self, query, interpretation):
            return {
                "status": "GENERATED",
                "model": "test-model",
                "product_subject": "men t-shirt",
                "brand": "US Polo",
                "search_query": "US Polo men t-shirt under 5000",
                "needs_clarification": False,
                "clarification_question": "",
                "confidence": 0.95,
                "budget_min": 0,
                "budget_max": 5000,
                "ranking_preference": "QUALITY",
            }

        def explain_results(self, query, interpretation, products):
            return {"status": "DISABLED", "reason": "test"}

    search = BrandSearch()
    agent = ShoppingAgent(
        search_service=search,
        review_service=NoopReviewService(),
        detector=NoopDetector(),
        groq_assistant=BrandGroq(),
    )
    result = agent.run(
        "t-shirt US Polo ka under 5000",
        include_links=False,
        include_review_shadow=False,
        use_ai_assistant=True,
    )

    assert search.calls == [('"US POLO" t-shirt under 5000', "tshirt")]
    assert result["interpreted_query"]["brand"] == "US POLO"
    assert [product["title"] for product in result["products"]] == [
        "U.S. Polo Assn. Cotton T-Shirt"
    ]


def test_agent_continues_when_first_provider_candidate_fails():
    class RecoveringBrandSearch:
        def __init__(self):
            self.calls = []

        def search(self, query, *, category=None):
            self.calls.append((query, category))
            if len(self.calls) == 1:
                raise SearchProviderError("First provider candidate failed")
            return [
                {
                    "title": "U.S. Polo Assn. Cotton T-Shirt",
                    "source": "Myntra",
                    "price": "₹1,299",
                    "rating": 4.5,
                    "reviews": 200,
                }
            ]

    search = RecoveringBrandSearch()
    result = _agent(search).run(
        "US POLO t-shirt under 5000",
        include_links=False,
        include_review_shadow=False,
    )

    assert result["status"] == "COMPLETED"
    assert len(search.calls) == 2
    assert result["interpreted_query"]["fallback_used"] is True
    assert result["products"][0]["title"] == "U.S. Polo Assn. Cotton T-Shirt"


def test_agent_repairs_messy_query_after_zero_provider_results():
    class RepairableSearch:
        def __init__(self):
            self.calls = []

        def search(self, query, *, category=None):
            self.calls.append((query, category))
            if "doll" not in query.casefold():
                return []
            return [
                {
                    "title": "Labubu Collectible Doll Toy",
                    "source": "Toy Store",
                    "price": "₹2,499",
                    "rating": 4.5,
                    "reviews": 250,
                }
            ]

    class RepairingGroq:
        def plan_query(self, query, interpretation):
            return {
                "status": "GENERATED",
                "model": "test-model",
                "product_subject": "labubu dall",
                "brand": "",
                "search_query": "labubu dall",
                "needs_clarification": True,
                "clarification_question": "",
                "confidence": 0.92,
                "budget_min": 0,
                "budget_max": 10000,
                "ranking_preference": "BALANCED",
            }

        def repair_query_after_no_results(self, query, interpretation, attempted_queries):
            return {
                "status": "GENERATED",
                "model": "test-model",
                "corrected_query": "labubu doll",
                "product_subject": "labubu doll",
                "brand": "",
                "correction_applied": True,
                "needs_clarification": False,
                "clarification_question": "",
                "confidence": 0.97,
            }

        def explain_results(self, query, interpretation, products):
            return {"status": "DISABLED", "reason": "test"}

    search = RepairableSearch()
    agent = ShoppingAgent(
        search_service=search,
        review_service=NoopReviewService(),
        detector=NoopDetector(),
        groq_assistant=RepairingGroq(),
    )
    result = agent.run(
        "labubu dall in 10000",
        include_links=False,
        include_review_shadow=False,
        use_ai_assistant=True,
    )

    assert result["status"] == "COMPLETED"
    assert search.calls[-1] == ("labubu doll under 10000", None)
    assert result["interpreted_query"]["original_query"] == "labubu dall in 10000"
    assert result["interpreted_query"]["query_repaired"] is True
    assert result["interpreted_query"]["corrected_query"] == (
        "labubu doll under 10000"
    )
    assert result["interpreted_query"]["product_subject"] == "labubu doll"
    assert result["products"][0]["title"] == "Labubu Collectible Doll Toy"
    assert any(
        step["tool"] == "groq_no_result_query_repair"
        and step["status"] == "COMPLETED"
        for step in result["trace"]
    )


def test_agent_uses_google_spelling_signal_before_product_search():
    class SpellingSearch:
        def __init__(self):
            self.spelling_calls = []
            self.search_calls = []

        def suggest_spelling(self, query):
            self.spelling_calls.append(query)
            return "labubu doll in 10000"

        def search(self, query, *, category=None):
            self.search_calls.append((query, category))
            assert query == "labubu doll under 10000"
            return [
                {
                    "title": "Pop Mart Labubu Collectible Doll",
                    "source": "Toy Store",
                    "price": "₹4,990",
                    "rating": 4.8,
                    "reviews": 320,
                }
            ]

    class UncertainGroq:
        def plan_query(self, query, interpretation):
            return {
                "status": "GENERATED",
                "model": "test-model",
                "product_subject": "labubu toll",
                "brand": "",
                "search_query": "under 10000",
                "needs_clarification": True,
                "clarification_question": "",
                "confidence": 0.9,
                "budget_min": 0,
                "budget_max": 10000,
                "ranking_preference": "BALANCED",
            }

        def repair_query_after_no_results(self, query, interpretation, attempted_queries):
            raise AssertionError("Provider spelling should fix the query before search")

        def explain_results(self, query, interpretation, products):
            return {"status": "DISABLED", "reason": "test"}

    search = SpellingSearch()
    agent = ShoppingAgent(
        search_service=search,
        review_service=NoopReviewService(),
        detector=NoopDetector(),
        groq_assistant=UncertainGroq(),
    )

    result = agent.run(
        "labubu toll in 10000",
        include_links=False,
        include_review_shadow=False,
        use_ai_assistant=True,
    )

    assert result["status"] == "COMPLETED"
    assert search.spelling_calls == ["labubu toll in 10000"]
    assert search.search_calls == [("labubu doll under 10000", None)]
    interpretation = result["interpreted_query"]
    assert interpretation["original_query"] == "labubu toll in 10000"
    assert interpretation["query_repaired"] is True
    assert interpretation["corrected_query"] == "labubu doll under 10000"
    assert interpretation["repair_source"] == "PROVIDER_SPELLCHECK"
    assert interpretation["product_subject"] == "labubu doll"
    assert any(
        step["tool"] == "google_spelling_fix" and step["status"] == "COMPLETED"
        for step in result["trace"]
    )


def test_agent_relaxes_open_query_to_core_subject_after_precise_attempts():
    class CoreSubjectSearch:
        def __init__(self):
            self.calls = []

        def search(self, query, *, category=None):
            self.calls.append((query, category))
            if query.casefold() != "labubu toll":
                return []
            return [
                {
                    "title": "Labubu Collectible Doll Toy",
                    "source": "Toy Store",
                    "price": "₹2,499",
                    "rating": 4.5,
                    "reviews": 250,
                }
            ]

    search = CoreSubjectSearch()
    result = _agent(search).run(
        "labubu toll in 10000",
        include_links=False,
        include_review_shadow=False,
    )

    assert result["status"] == "COMPLETED"
    assert search.calls[-1] == ("labubu toll", None)
    assert result["interpreted_query"]["fallback_used"] is True
    assert result["products"][0]["title"] == "Labubu Collectible Doll Toy"


def test_agent_grounds_unclear_subject_in_repeated_product_titles():
    class SemanticSearch:
        def search(self, query, *, category=None):
            assert query == "sun class"
            return [
                {
                    "title": "Classic Aviator Sunglasses for Men",
                    "source": "Store A",
                    "price": "₹399",
                    "rating": 4.3,
                    "reviews": 120,
                },
                {
                    "title": "UV Protection Sunglasses for Women",
                    "source": "Store B",
                    "price": "₹499",
                    "rating": 4.4,
                    "reviews": 180,
                },
                {
                    "title": "Polarized Sunglasses Unisex",
                    "source": "Store C",
                    "price": "₹599",
                    "rating": 4.5,
                    "reviews": 240,
                },
            ]

    class UncertainGroq:
        def plan_query(self, query, interpretation):
            return {
                "status": "GENERATED",
                "model": "test-model",
                "product_subject": "sun class",
                "brand": "",
                "search_query": "",
                "needs_clarification": True,
                "clarification_question": "",
                "confidence": 0.3,
                "budget_min": 0,
                "budget_max": 0,
                "ranking_preference": "BALANCED",
            }

        def repair_query_after_no_results(self, query, interpretation, attempted_queries):
            raise AssertionError("Semantic provider results already exist")

        def explain_results(self, query, interpretation, products):
            return {"status": "DISABLED", "reason": "test"}

    agent = ShoppingAgent(
        search_service=SemanticSearch(),
        review_service=NoopReviewService(),
        detector=NoopDetector(),
        groq_assistant=UncertainGroq(),
    )
    result = agent.run(
        "sun class",
        include_links=False,
        include_review_shadow=False,
        use_ai_assistant=True,
    )

    interpretation = result["interpreted_query"]
    assert result["status"] == "COMPLETED"
    assert interpretation["product_subject"] == "sunglasses"
    assert interpretation["corrected_query"] == "sunglasses"
    assert interpretation["repair_source"] == "RESULT_GROUNDED"
    assert any(
        step["tool"] == "result_grounded_intent"
        and step["status"] == "COMPLETED"
        for step in result["trace"]
    )
