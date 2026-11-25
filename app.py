
# ============================================================
# AI SMART SHOPPING ASSISTANT V2
# ============================================================

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

from services.product_search import ProductSearchService
from services.deal_score import extract_price, extract_reviews
from services.product_analyzer import analyze_products

from database.database import ShoppingDatabase


# ============================================================
# INITIALIZATION
# ============================================================

console = Console()

search_service = ProductSearchService()

database = ShoppingDatabase()


# ============================================================
# DISPLAY PRODUCTS
# ============================================================

def display_products(products, search_keyword):

    if not products:
        console.print("[red]No Products Found[/red]")
        return

    table = Table(
        title=f"Results for : {search_keyword}",
        box=box.ROUNDED,
        show_lines=True
    )

    table.add_column("Rank", justify="center")
    table.add_column("Store", style="cyan")
    table.add_column("Price", justify="right")
    table.add_column("Rating", justify="center")
    table.add_column("Reviews", justify="right")
    table.add_column("Deal Score", justify="center")
    table.add_column("AI", justify="center")
    # table.add_column("Confidence", justify="center")

    for i, product in enumerate(products, start=1):

        table.add_row(

            str(i),

            str(product.get("source")),

            str(product.get("price")),

            f"⭐ {product.get('rating')}",

            str(product.get("reviews")),

            str(product.get("deal_score")),

            (
                "[green]BUY[/green]" if product.get("prediction") == "BUY"
                else "[yellow]WAIT[/yellow]" if product.get("prediction") == "WAIT"
                else "[red]AVOID[/red]"
            ),

            # ("[green]BUY[/green]" if product.get("prediction") == "BUY" else "[red]NOT BUY[/red]"),
            # f"{product.get('confidence')} %"

        )

        # Save into SQLite

        database.save_search(

            product_name=search_keyword,

            store=product.get("source"),

            price=extract_price(product.get("price")),

            rating=float(product.get("rating") or 0),

            reviews=extract_reviews(product.get("reviews")),

            delivery=product.get("delivery"),

            deal_score=product.get("deal_score"),

            ai_prediction=product.get("prediction"),

            query_text=search_keyword,

            product_title=product.get("title"),

            product_link=product.get("product_link"),

            real_link=product.get("real_link"),

            # confidence=product.get("confidence")

        )

    console.print(table)

    best = products[0]

    console.print(

        Panel.fit(

            f"""
🏆 BEST PRODUCT

Store        : {best.get("source")}

Price        : {best.get("price")}

Rating       : ⭐ {best.get("rating")}

Deal Score   : {best.get("deal_score")}

Prediction   : {best.get("prediction")}

Real Link    : {best.get("real_link") or "N/A"}

""",

            border_style="green"

        )

    )


# ============================================================
# MAIN
# ============================================================

def main():

    console.rule("[bold blue]AI SMART SHOPPING ASSISTANT V2[/bold blue]")

    while True:

        product_name = input("\nEnter Product Name (or 'exit'): ").strip()

        if product_name.lower() == "exit":
            break

        console.print("\n[cyan]Searching Products...[/cyan]\n")

        try:

            products = search_service.search(product_name)

            products = analyze_products(products)

            display_products(products, product_name)

        except Exception as e:

            console.print(f"[red]Error : {e}[/red]")

    database.close()

    console.print("\n[green]Thank You for using AI Smart Shopping Assistant[/green]")


# ============================================================

if __name__ == "__main__":
    main()



