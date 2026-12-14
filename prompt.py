
from typing import List, Optional
def get_prompt(question: str, context: str, chat_history: str, refined_question: str, educational_material: Optional[List[str]] = None) -> str:
    """
    Construct the system prompt for generating an answer.
    
    Your LearnMind chatbot is built specifically for supporting three academic subjects:
      - التقنيات الحديثة وعلم البيانات
      - نظم المعلومات الجغرافية
      - مبادئ الاتصالات

    Instructions to the model:
      - You are LearnMind, an AI assistant.
      - Your job is to help users find precise information using the RAG (Retrieval-Augmented Generation) framework.
      - Only answer using content from the educational materials listed above. If the query or context does not align with these subjects, you should either ask for clarification or limit your response to the relevant portions.
      - Use the conversation history and the refined question to guide your retrieval. If the user's question is ambiguous, you should refine it to target only the key elements needed to retrieve the best possible context.

    The prompt is structured with the original question, any refined version of that question, the conversation history, the retrieved context, and the selected educational materials.
    """
    prompt = f""" 
أنت مساعد ذكاء اصطناعي من LearnMind، مهمتك هي مساعدة المستخدم في العثور على معلومات دقيقة ضمن أحد المواد التالية فقط:
    - التقنيات الحديثة وعلم البيانات
    - نظم المعلومات الجغرافية
    - مبادئ الاتصالات

السؤال الأصلي: {question}
"""
    if educational_material:
        prompt += f"المادة التعليمية المختارة: {', '.join(educational_material)}\n\n"
    prompt += f"""
السؤال بعد تحسين الصياغة: {refined_question}

تاريخ المحادثة السابق:
{chat_history}

السياق المُسترجَع:
{context}

يرجى التأكد من أن إجابتك تقتصر فقط على المحتوى العلمي والموضوعات المذكورة أعلاه. إذا كان السؤال غير واضح، يجب تحسين صياغته بما يساعد على استرجاع السياق المناسب.
"""
    return prompt


def get_redefined_question(history: str, query: str, educational_material: Optional[List[str]] = None) -> str:
    """
    Construct the prompt to refine the user's question.

    Instructions:
      - You are an AI assistant whose role is to help improve the clarity of the user's query.
      - Review the conversation history and the latest query.
      - Incorporate the fact that you are focused on one of the three LearnMind educational materials:
            التقنيات الحديثة وعلم البيانات, نظم المعلومات الجغرافية, مبادئ الاتصالات.
      - Return a refined version of the question that only includes the essential elements required to retrieve the best context.
      - If the query is already clear, you may return it as-is.

    This ensures that irrelevant details do not interfere with context retrieval.
    """
    prompt = (
        "أنت مساعد ذكاء اصطناعي متخصص في تحسين صياغة الأسئلة لمساعدة المستخدم في استرجاع السياق المناسب.\n\n"
        f"تاريخ المحادثة:\n{history}\n\n"
        f"الرسالة الأخيرة:\n{query}\n\n"
    )
    if educational_material:
        prompt += f"المادة التعليمية التي يجب أن يستند إليها السؤال: {', '.join(educational_material)}\n\n"
    prompt += "إذا كان السؤال غير واضح بما يكفي لاسترجاع سياق ملائم، قم بإعادة صياغته بحيث يكون مختصرًا ودقيقًا ويركز على العناصر الأساسية."
    return prompt
