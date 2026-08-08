"""
Generates synthetic resumes + job descriptions so the pipeline can be run
end-to-end without needing real candidate data.

Run once: python generate_sample_data.py
Produces 30 resumes in data/resumes/ and 5 JDs in data/job_descriptions/.
"""

import os
import random

RESUME_DIR = "data/resumes"
JD_DIR = "data/job_descriptions"

random.seed(42)

FIRST_NAMES = ["Alex", "Jordan", "Priya", "Wei", "Maria", "Sam", "Fatima", "Liam",
               "Chen", "Aisha", "Diego", "Nina", "Omar", "Kavya", "Ethan", "Sara",
               "Raj", "Emma", "Yuki", "Carlos", "Zoe", "Ravi", "Ana", "Tom",
               "Mei", "Ivan", "Lena", "Noah", "Sofia", "Kai"]
LAST_NAMES = ["Chen", "Patel", "Garcia", "Kim", "Smith", "Nguyen", "Khan", "Rossi",
              "Silva", "Johansson", "Lopez", "Muller", "Sato", "Cohen", "Adeyemi",
              "Novak", "Dubois", "Kowalski", "Reyes", "Andersen"]

ROLES = [
    {
        "title": "Software Engineer",
        "skills": ["Python", "Java", "REST APIs", "Docker", "Kubernetes", "SQL", "Git", "AWS"],
        "degree": "B.S. in Computer Science",
    },
    {
        "title": "Data Scientist",
        "skills": ["Python", "Machine Learning", "TensorFlow", "PyTorch", "SQL",
                   "Pandas", "Statistics", "scikit-learn"],
        "degree": "M.S. in Data Science",
    },
    {
        "title": "Product Manager",
        "skills": ["Product Strategy", "Agile", "Roadmapping", "SQL", "A/B Testing",
                   "Stakeholder Management", "Jira"],
        "degree": "MBA",
    },
    {
        "title": "DevOps Engineer",
        "skills": ["AWS", "Terraform", "Kubernetes", "Docker", "CI/CD", "Python", "Linux"],
        "degree": "B.S. in Computer Engineering",
    },
    {
        "title": "UX Designer",
        "skills": ["Figma", "User Research", "Prototyping", "Wireframing", "HTML/CSS",
                   "Design Systems"],
        "degree": "B.A. in Design",
    },
    {
        "title": "ML Engineer",
        "skills": ["Python", "Machine Learning", "PyTorch", "MLOps", "AWS", "Docker",
                   "Deep Learning", "NLP"],
        "degree": "M.S. in Computer Science",
    },
]

COMPANIES = ["Nimbus Tech", "Bluepeak Labs", "Vertex Systems", "Horizon Data",
             "Cobalt Software", "Ridgeline AI", "Fernwood Analytics", "Solace Digital"]

SUMMARY_TEMPLATES = [
    "Results-driven {title} with {years} years of experience building scalable systems and leading cross-functional projects.",
    "{title} with {years} years of hands-on experience delivering high-impact products in fast-paced environments.",
    "Detail-oriented {title} with {years} years of professional experience specializing in {skill1} and {skill2}.",
]


def make_resume(first, last, role):
    years = random.randint(1, 12)
    n_skills = random.randint(5, len(role["skills"]))
    skills = random.sample(role["skills"], n_skills)
    summary = random.choice(SUMMARY_TEMPLATES).format(
        title=role["title"], years=years, skill1=skills[0], skill2=skills[-1]
    )

    n_jobs = min(3, max(1, years // 3 + 1))
    experience_lines = []
    remaining_years = years
    for i in range(n_jobs):
        stint = max(1, remaining_years // (n_jobs - i)) if (n_jobs - i) > 0 else 1
        remaining_years -= stint
        company = random.choice(COMPANIES)
        bullet_skills = random.sample(skills, min(3, len(skills)))
        experience_lines.append(
            f"{role['title']} | {company} | {stint} years\n"
            f"- Built and maintained systems using {', '.join(bullet_skills)}\n"
            f"- Collaborated with cross-functional teams to ship features on schedule\n"
            f"- Improved key performance metrics through targeted technical improvements\n"
        )

    resume = f"""{first} {last}
Email: {first.lower()}.{last.lower()}@email.com | Phone: (555) 010-{random.randint(1000,9999)}

SUMMARY
{summary}

EXPERIENCE
{chr(10).join(experience_lines)}

EDUCATION
{role['degree']}, State University, {2024 - years - random.randint(0,3)}

SKILLS
{', '.join(skills)}

PROJECTS
- Led a project applying {random.choice(skills)} to improve system reliability
- Contributed to open-source tooling related to {random.choice(skills)}
"""
    return resume, years


def main():
    os.makedirs(RESUME_DIR, exist_ok=True)
    os.makedirs(JD_DIR, exist_ok=True)

    used_names = set()
    for i in range(30):
        while True:
            first = random.choice(FIRST_NAMES)
            last = random.choice(LAST_NAMES)
            if (first, last) not in used_names:
                used_names.add((first, last))
                break
        role = random.choice(ROLES)
        resume_text, years = make_resume(first, last, role)
        filename = f"{first.lower()}_{last.lower()}.txt"
        with open(os.path.join(RESUME_DIR, filename), "w") as f:
            f.write(resume_text)

    jds = [
        (
            "senior_ml_engineer.txt",
            """Senior Machine Learning Engineer

We are looking for a Senior ML Engineer to join our AI platform team.

Requirements:
- 5+ years of experience in Python
- Strong experience with Machine Learning, PyTorch, and Deep Learning
- Experience deploying models with MLOps and Docker
- Familiarity with AWS
- Experience with NLP is a plus

Responsibilities:
- Design and deploy production ML models
- Collaborate with data science and product teams
- Own the ML infrastructure roadmap
""",
        ),
        (
            "backend_software_engineer.txt",
            """Backend Software Engineer

Requirements:
- 3+ years of experience in Python or Java
- Experience with REST APIs and SQL
- Familiarity with Docker and Kubernetes
- AWS experience preferred

Responsibilities:
- Build and maintain backend services
- Write clean, tested, maintainable code
- Participate in on-call rotation
""",
        ),
        (
            "data_scientist.txt",
            """Data Scientist

Requirements:
- 2+ years of experience with Python and Statistics
- Experience with Pandas, scikit-learn
- Strong SQL skills
- Experience with A/B Testing a plus

Responsibilities:
- Analyze large datasets to generate business insights
- Build predictive models
- Present findings to stakeholders
""",
        ),
        (
            "product_manager.txt",
            """Senior Product Manager

Requirements:
- 5+ years of experience in Product Management
- Strong background in Agile and Roadmapping
- Experience with SQL and A/B Testing
- Excellent Stakeholder Management skills

Responsibilities:
- Define product strategy and roadmap
- Work closely with engineering and design
- Analyze product metrics to drive decisions
""",
        ),
        (
            "devops_engineer.txt",
            """DevOps Engineer

Requirements:
- 3+ years of experience with AWS and Terraform
- Strong Kubernetes and Docker experience
- Experience building CI/CD pipelines
- Python scripting experience

Responsibilities:
- Manage cloud infrastructure
- Automate deployment pipelines
- Improve system reliability and observability
""",
        ),
    ]

    for filename, content in jds:
        with open(os.path.join(JD_DIR, filename), "w") as f:
            f.write(content)

    print(f"Generated 30 resumes in {RESUME_DIR}/")
    print(f"Generated {len(jds)} job descriptions in {JD_DIR}/")


if __name__ == "__main__":
    main()
