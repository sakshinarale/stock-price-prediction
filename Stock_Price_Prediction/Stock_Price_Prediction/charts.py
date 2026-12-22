"""Matplotlib graphs."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

BLUE, ORANGE, RED = "#1565e8", "#f5871f", "#e53935"


def _new_chart(title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.set_title(title, fontweight="bold", loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    return fig, ax


def _format_dates(ax):
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def trend_chart(results):
    fig, ax = _new_chart("Stock Price Trend (test period)", "Date", "Stock Price (₹)")
    ax.plot(results["Date"], results["Actual_Price"], color=BLUE, lw=1.4, label="Actual Price")
    ax.plot(results["Date"], results["Predicted_Price"], color=ORANGE, lw=1.4, label="Predicted Price")
    _format_dates(ax)
    ax.legend()
    fig.tight_layout()
    return fig


def scatter_chart(results):
    fig, ax = _new_chart("Actual vs Predicted Prices", "Actual Price (₹)", "Predicted Price (₹)")
    ax.scatter(results["Actual_Price"], results["Predicted_Price"], s=14, color=BLUE, label="Predictions")
    low = results[["Actual_Price", "Predicted_Price"]].min().min()
    high = results[["Actual_Price", "Predicted_Price"]].max().max()
    ax.plot([low, high], [low, high], "--", color=RED, label="Ideal Line")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def price_history_chart(data):
    fig, ax = _new_chart("Open, High, Low and Close", "Date", "Price (₹)")
    for column in ["Open", "High", "Low", "Close"]:
        ax.plot(data["Date"], data[column], lw=0.9, label=column)
    _format_dates(ax)
    ax.legend()
    fig.tight_layout()
    return fig


def volume_chart(data):
    fig, ax = _new_chart("Trading Volume", "Date", "Shares traded")
    ax.fill_between(data["Date"], data["Volume"], color=BLUE, alpha=0.6)
    _format_dates(ax)
    fig.tight_layout()
    return fig
