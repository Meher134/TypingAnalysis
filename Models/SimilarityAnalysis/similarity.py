from sentence_transformers import SentenceTransformer, util

teacher_summary = """
Servlet is a technology i.e. used to create web application.
Servlet is an API that provides many interfaces and classes including documentations.
Servlet is an interface that must be implemented for creating any servlet.
Servlet is a class that extend the capabilities of the servers and respond to the incoming request. It can respond to any type of requests.
Servlet is a web component that is deployed on the server to create dynamic web page.
"""

student_essays = {
    "partial": """
    A servlet is a technology that is used to create web applications. It has different classes and interfaces that help in handling requests and responses. It is a web component that runs on a server and can generate dynamic content.
    """
}

ai_essay = {
    "essay": """ 
    Servlet is a Java technology used to create dynamic web applications. It is:

An API that includes interfaces, classes, and documentation for web development.

An interface that must be implemented to create a servlet.

A class that extends server capabilities and handles incoming requests of various types.

A web component deployed on a server to generate dynamic web pages.
    """
}

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

embedding_teacher = model.encode(teacher_summary, convert_to_tensor=True)

def interpret_score(score):
    if score >= 0.85:
        return "Excellent"
    elif score >= 0.7:
        return "Good"
    elif score >= 0.5:
        return "Partial"
    else:
        return "Low Sim"

for level, essay in student_essays.items():
    embedding_student = model.encode(essay, convert_to_tensor=True)
    cos_sim = util.pytorch_cos_sim(embedding_teacher, embedding_student).item()
    feedback = interpret_score(cos_sim)
    print(f"Essay Level: {level.capitalize()}")
    print(f"Similarity Score: {cos_sim:.4f}")
    print(f"Feedback: {feedback}\n")

embedding_ai = model.encode(ai_essay['essay'], convert_to_tensor=True)
cos_sim_ai = util.pytorch_cos_sim(embedding_teacher, embedding_ai).item()
feedback_ai = interpret_score(cos_sim_ai)
print(f"AI Essay Similarity Score: {cos_sim_ai:.4f}")
print(f"AI Essay Feedback: {feedback_ai}\n")
