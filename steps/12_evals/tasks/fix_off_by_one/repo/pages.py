def page_count(items, per_page):
    """Number of pages needed to show `items` items, `per_page` per page."""
    return items // per_page
