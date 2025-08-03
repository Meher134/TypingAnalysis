import os
import json
from datetime import datetime
from flask import Blueprint, request, render_template, jsonify

from app.utils.analyzer import TypingAnalyzer
from app.utils.spell_grammar import GrammarChecker
from app.utils.stylometry import StylometryAnalyzer


main = Blueprint('main', __name__)

UPLOAD_DIR = os.path.join("app", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@main.route("/")
def home():
    return render_template("typing.html") 


@main.route("/submit", methods=["POST"])
def submit_typing_data():
    try:
        data = request.get_json()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"copy_typing_log_{timestamp}.json"
        log_filepath = os.path.join(UPLOAD_DIR, log_filename)

        with open(log_filepath, "w") as f:
            json.dump(data, f, indent=2)

        analyzer = TypingAnalyzer(log_filepath)
        typing_metrics = analyzer.analyze()

        grammar_checker = GrammarChecker(log_filepath)
        grammar_report = grammar_checker.check_grammar()

        stylometry = StylometryAnalyzer(log_filepath)
        style_report = stylometry.run()

        report = {
            "typing_metrics": typing_metrics,
            "grammar_report": {
                "total_issues": grammar_report["total_issues"],
                "issues": grammar_report["grammar_issues"]
            },
            "stylometry_report": style_report,
            
        }

        with open(log_filepath, "r") as f:
            original_data = json.load(f)

        original_data["analysis_report"] = report

        with open(log_filepath, "w") as f:
            json.dump(original_data, f, indent=2)


        return jsonify({
            "status": "success",
            "message": "Analysis completed.",
            "report": report
        }), 200

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": "An error occurred during analysis.",
            "error": str(e)
        }), 500
