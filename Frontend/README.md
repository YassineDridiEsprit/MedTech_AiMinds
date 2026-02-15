# Hackathon 2026 - AI Wellness & Self-Improvement 🚀

Site web moderne pour le projet de hackathon avec Django, présentant les 5 composants de l'équipe.

## 🎨 Features

- ✨ Interface moderne avec animations CSS
- 🎨 Palette de couleurs Wellness & Self-Improvement
- 📱 Design responsive
- 🧠 Pages dédiées pour chaque composant:
  - AI & Reasoning Lead
  - Multimodal Processing
  - Memory Architect
  - Automation Engineer
  - UX & Demo Lead

## 🚀 Installation

1. **Installer les dépendances:**
```bash
pip install -r requirements.txt
```

2. **Lancer les migrations:**
```bash
python manage.py migrate
```

3. **Lancer le serveur de développement:**
```bash
python manage.py runserver
```

4. **Ouvrir le navigateur:**
```
http://127.0.0.1:8000/
```

## 📁 Structure du Projet

```
Hackathon/
├── hackathon_project/       # Configuration Django
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── core/                    # Application principale
│   ├── views.py
│   ├── urls.py
│   └── ...
├── templates/               # Templates HTML
│   ├── base.html
│   ├── home.html
│   ├── ai_reasoning.html
│   ├── multimodal.html
│   ├── memory.html
│   ├── automation.html
│   └── demo.html
├── static/                  # Fichiers statiques
│   └── css/
│       └── style.css
├── manage.py
└── requirements.txt
```

## 🎨 Palette de Couleurs

- **Deep Navy** (#0D1B2A) - Fond principal
- **Soft Slate** (#1B263B) - Textes secondaires
- **Vibrant Teal** (#1B2CD8 / #00BFA6) - Accents
- **Bright Coral** (#FF6B6B) - Call-to-actions
- **Cool Mist** (#A9BCD0) - Textes légers

## 👥 Équipe

1. 🧠 **AI & Reasoning Lead** - LLM, Prompts, Verification
2. 📄 **Multimodal Processing** - PDF, OCR, Extraction
3. 💾 **Memory Architect** - FAISS, Metadata, Persistence
4. ⚙️ **Automation Engineer** - Folder Watcher, Pipeline
5. ✨ **UX & Demo Lead** - Streamlit, Demo Flow, Pitch

## 📝 Pages Disponibles

- `/` - Page d'accueil
- `/ai-reasoning/` - AI & Reasoning Lead
- `/multimodal/` - Multimodal Processing
- `/memory/` - Memory Architect
- `/automation/` - Automation Engineer
- `/demo/` - UX & Demo Lead

## 🛠️ Technologies

- Django 4.2+
- HTML5
- CSS3 (avec animations et gradients)
- Police: Inter (Google Fonts)

## 💡 Développement

Pour créer un superutilisateur admin:
```bash
python manage.py createsuperuser
```

Accéder à l'admin:
```
http://127.0.0.1:8000/admin/
```

## 📄 Licence

Projet Hackathon 2026 - Team AI Wellness & Self-Improvement

Made with ❤️ and Django
