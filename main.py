# main.py
from openai import OpenAI
import anthropic
import gradio as gr
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

# Initialize API clients
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


def generate_cover_letter_openai(job_description, resume):
    """Generate cover letter using OpenAI GPT-4"""
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant that creates professional cover letters.",
        },
        {
            "role": "user",
            "content": (
                f"Given the following job description and resume, create a professional cover letter:\n\n"
                f"Job Description:\n{job_description}\n\n"
                f"Resume:\n{resume}\n\n"
            ),
        },
    ]

    response = openai_client.chat.completions.create(
        model="gpt-4", messages=messages, max_tokens=1500, temperature=0.7
    )

    return response.choices[0].message.content.strip()


def generate_cover_letter_anthropic(job_description, resume):
    """Generate cover letter using Anthropic Claude"""
    prompt = f"""Given the following job description and resume, create a professional cover letter:

Job Description:
{job_description}

Resume:
{resume}

Please write a compelling and professional cover letter that:
- Highlights relevant experience from the resume
- Addresses the specific requirements mentioned in the job description
- Shows enthusiasm for the role and company
- Maintains a professional yet personable tone
- Is concise but comprehensive"""

    response = anthropic_client.messages.create(
        model="claude-opus-4-1-20250805",
        max_tokens=1500,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}],
    )

    return response.content[0].text.strip()


def generate_cover_letter(job_description, resume, llm_choice):
    """Main function that routes to the selected LLM"""
    try:
        if llm_choice == "OpenAI GPT-4":
            return generate_cover_letter_openai(job_description, resume)
        elif llm_choice == "Anthropic Claude":
            return generate_cover_letter_anthropic(job_description, resume)
        else:
            return "Please select a valid LLM option."
    except Exception as e:
        return f"Error generating cover letter: {str(e)}"


# Define the Gradio interface
def create_interface():
    with gr.Blocks(title="Cover Letter Generator") as app:
        gr.Markdown("# 📝 Cover Letter Generator")
        gr.Markdown(
            "Generate professional cover letters using either OpenAI GPT-4 or Anthropic Claude"
        )

        with gr.Row():
            with gr.Column(scale=2):
                job_description = gr.Textbox(
                    label="Job Description",
                    placeholder="Paste the job description here...",
                    lines=8,
                )
                resume = gr.Textbox(
                    label="Resume",
                    placeholder="Paste your resume text here...",
                    lines=12,
                )

            with gr.Column(scale=1):
                llm_choice = gr.Dropdown(
                    choices=["OpenAI GPT-4", "Anthropic Claude"],
                    value="OpenAI GPT-4",
                    label="Choose LLM",
                    info="Select which AI model to use",
                )

                generate_btn = gr.Button(
                    "🚀 Generate Cover Letter", variant="primary", size="lg"
                )

                gr.Markdown("### Model Information")
                gr.Markdown("""
                **OpenAI GPT-4**: Excellent at creative writing and detailed analysis

                **Anthropic Claude**: Strong at following instructions and professional writing
                """)

        cover_letter_output = gr.Textbox(
            label="Generated Cover Letter",
            placeholder="Your generated cover letter will appear here...",
            lines=20,
            show_copy_button=True,
        )

        generate_btn.click(
            generate_cover_letter,
            inputs=[job_description, resume, llm_choice],
            outputs=cover_letter_output,
        )

        # Add examples
        gr.Examples(
            examples=[
                [
                    "We are looking for a Senior Software Engineer with experience in Python, React, and cloud technologies. The ideal candidate will have 5+ years of experience building scalable web applications.",
                    "John Doe\nSoftware Engineer with 6 years of experience in Python, JavaScript, and AWS. Built multiple web applications serving 100k+ users. Experience with React, Django, and microservices architecture.",
                    "OpenAI GPT-4",
                ]
            ],
            inputs=[job_description, resume, llm_choice],
        )

    return app


# Run the application
if __name__ == "__main__":
    interface = create_interface()
    interface.launch(debug=True)
