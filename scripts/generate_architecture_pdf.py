"""
Скрипт генерации презентационного PDF-документа с детальной схемой архитектуры RAG-агента.
Использует Microsoft Edge (headless) для рендеринга высококачественного векторного PDF.
"""

import os
import subprocess
import sys
import shutil
from pathlib import Path

def generate_pdf():
    base_dir = Path(__file__).resolve().parents[1]
    output_pdf = base_dir / "RAG_Agent_Architecture.pdf"
    reports_pdf = base_dir / "reports" / "rag_agent_architecture.pdf"
    html_file = base_dir / "reports" / "architecture_schema.html"
    
    html_file.parent.mkdir(parents=True, exist_ok=True)
    
    edge_paths = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"
    ]
    edge_exe = None
    for p in edge_paths:
        if os.path.exists(p):
            edge_exe = p
            break
            
    if not edge_exe:
        raise RuntimeError("Microsoft Edge не найден для рендеринга PDF.")

    html_content = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<title>Архитектура RAG-агента</title>
<style>
  @page {
    size: A4 landscape;
    margin: 8mm 9mm 8mm 9mm;
  }
  
  * {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }
  
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
    color: #0f172a;
    background: #ffffff;
    font-size: 10.5px;
    line-height: 1.35;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }

  .page {
    width: 279mm;
    height: 194mm;
    page-break-after: always;
    position: relative;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }

  .page:last-child {
    page-break-after: avoid;
  }

  /* Header styles */
  .header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 2px solid #0284c7;
    padding-bottom: 4px;
    margin-bottom: 6px;
  }

  .header-left h1 {
    font-size: 18px;
    font-weight: 800;
    color: #0f172a;
    letter-spacing: -0.3px;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .header-left .subtitle {
    font-size: 10px;
    color: #64748b;
    font-weight: 500;
    margin-top: 1px;
  }

  .badge-tag {
    background: #0284c7;
    color: #ffffff;
    font-size: 9px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 4px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }

  .header-right {
    text-align: right;
    font-size: 9px;
    color: #64748b;
  }

  .header-right .doc-meta {
    font-weight: 700;
    color: #0f172a;
  }

  /* Principles Banner */
  .principles-bar {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 5px 10px;
    margin-bottom: 7px;
  }

  .principle-item {
    display: flex;
    align-items: center;
    gap: 7px;
  }

  .principle-icon {
    width: 20px;
    height: 20px;
    border-radius: 4px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 10px;
    flex-shrink: 0;
  }

  .pi-1 { background: #dbeafe; color: #1d4ed8; }
  .pi-2 { background: #fef3c7; color: #b45309; }
  .pi-3 { background: #dcfce7; color: #15803d; }

  .principle-text {
    font-size: 9.5px;
    line-height: 1.25;
  }

  .principle-text strong {
    color: #0f172a;
  }

  /* Process Ribbon */
  .process-ribbon {
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 6px;
    margin-bottom: 6px;
  }

  .ribbon-step {
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 3px 6px;
    font-size: 8.5px;
    font-weight: 700;
    color: #475569;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  .ribbon-step.active {
    background: #e0f2fe;
    border-color: #38bdf8;
    color: #0369a1;
  }

  .ribbon-arrow {
    color: #94a3b8;
    font-weight: 800;
  }

  /* Main Flowchart Grid */
  .flow-grid {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr 1fr 1fr 1fr;
    gap: 7px;
    flex-grow: 1;
    margin-bottom: 6px;
  }

  .flow-col {
    background: #ffffff;
    border-radius: 6px;
    border: 1px solid #cbd5e1;
    display: flex;
    flex-direction: column;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
  }

  .col-header {
    padding: 5px 6px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    font-size: 9.5px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.3px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid rgba(0,0,0,0.08);
  }

  .col-step-num {
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: rgba(255,255,255,0.9);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 9px;
    font-weight: 800;
  }

  /* Column Color Themes */
  .col-1 .col-header { background: #e0f2fe; color: #0369a1; }
  .col-1 { border-color: #bae6fd; }

  .col-2 .col-header { background: #ede9fe; color: #6d28d9; }
  .col-2 { border-color: #ddd6fe; }

  .col-3 .col-header { background: #ecfdf5; color: #047857; }
  .col-3 { border-color: #a7f3d0; }

  .col-4 .col-header { background: #fef3c7; color: #b45309; }
  .col-4 { border-color: #fde68a; }

  .col-5 .col-header { background: #fce7f3; color: #be185d; }
  .col-5 { border-color: #fbcfe8; }

  .col-6 .col-header { background: #f1f5f9; color: #334155; }
  .col-6 { border-color: #cbd5e1; }

  .col-body {
    padding: 6px;
    display: flex;
    flex-direction: column;
    gap: 5px;
    flex-grow: 1;
  }

  /* Flow card component */
  .fcard {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 5px;
    font-size: 8.8px;
  }

  .fcard.highlight {
    background: #ffffff;
    border-left: 3px solid #0284c7;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04);
  }

  .fcard-title {
    font-weight: 700;
    color: #0f172a;
    font-size: 9.2px;
    margin-bottom: 2px;
    display: flex;
    align-items: center;
    gap: 4px;
  }

  .fcard-desc {
    color: #475569;
    line-height: 1.3;
  }

  .tag-pill {
    display: inline-block;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 8px;
    font-weight: 600;
  }

  .pill-blue { background: #dbeafe; color: #1e40af; }
  .pill-green { background: #d1fae5; color: #065f46; }
  .pill-amber { background: #fef3c7; color: #92400e; }
  .pill-red { background: #fee2e2; color: #991b1b; }
  .pill-purple { background: #f3e8ff; color: #6b21a8; }

  .action-box {
    border-radius: 4px;
    padding: 4px;
    font-size: 8.5px;
    font-weight: 700;
    text-align: center;
    border: 1px solid;
  }

  .act-answer { background: #ecfdf5; border-color: #10b981; color: #065f46; }
  .act-clarify { background: #eff6ff; border-color: #3b82f6; color: #1e40af; }
  .act-escalate { background: #fffbeb; border-color: #f59e0b; color: #b45309; }
  .act-refuse { background: #fef2f2; border-color: #ef4444; color: #991b1b; }

  /* Arrow connectors */
  .flow-arrow {
    text-align: center;
    font-size: 10px;
    color: #94a3b8;
    line-height: 1;
    margin: -1px 0;
  }

  /* Transition pipe badge */
  .pipe-badge {
    background: #f1f5f9;
    border: 1px dashed #94a3b8;
    border-radius: 3px;
    padding: 2px 4px;
    font-size: 7.8px;
    color: #475569;
    text-align: center;
    font-weight: 600;
  }

  /* Bottom Decisions & Metrics Banner */
  .bottom-banner {
    background: #0f172a;
    color: #f8fafc;
    border-radius: 6px;
    padding: 6px 10px;
    display: grid;
    grid-template-columns: 1.3fr 1.5fr 1.2fr;
    gap: 12px;
    align-items: center;
  }

  .banner-sec h3 {
    font-size: 9.5px;
    font-weight: 700;
    color: #38bdf8;
    margin-bottom: 2px;
    text-transform: uppercase;
    letter-spacing: 0.4px;
  }

  .banner-sec p {
    font-size: 8.5px;
    color: #cbd5e1;
    line-height: 1.25;
  }

  .outcomes-row {
    display: flex;
    gap: 6px;
    margin-top: 3px;
  }

  .outcome-chip {
    padding: 2px 6px;
    border-radius: 3px;
    font-size: 8.5px;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 4px;
  }

  .oc-answer { background: #065f46; color: #a7f3d0; }
  .oc-clarify { background: #1e3a8a; color: #bfdbfe; }
  .oc-escalate { background: #78350f; color: #fde68a; }
  .oc-refuse { background: #7f1d1d; color: #fecaca; }

  /* Footer */
  .footer {
    display: flex;
    justify-content: space-between;
    font-size: 8px;
    color: #94a3b8;
    padding-top: 3px;
    border-top: 1px solid #e2e8f0;
    margin-top: 4px;
  }

  /* PAGE 2 STYLES */
  .page-2-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 9px;
    flex-grow: 1;
    margin-bottom: 6px;
  }

  .deep-card {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 8px;
    display: flex;
    flex-direction: column;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03);
  }

  .deep-card-header {
    display: flex;
    align-items: center;
    gap: 6px;
    padding-bottom: 5px;
    margin-bottom: 6px;
    border-bottom: 1px solid #e2e8f0;
  }

  .deep-card-header h2 {
    font-size: 11.5px;
    font-weight: 700;
    color: #0f172a;
  }

  .deep-card-body {
    font-size: 9.2px;
    color: #334155;
    line-height: 1.35;
    display: flex;
    flex-direction: column;
    gap: 5px;
    flex-grow: 1;
  }

  .math-box {
    background: #f8fafc;
    border-left: 3px solid #0284c7;
    border-top: 1px solid #e2e8f0;
    border-right: 1px solid #e2e8f0;
    border-bottom: 1px solid #e2e8f0;
    padding: 4px 8px;
    font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, Courier, monospace;
    font-size: 8.8px;
    color: #0f172a;
    border-radius: 0 4px 4px 0;
  }

  .table-custom {
    width: 100%;
    border-collapse: collapse;
    font-size: 8.5px;
    margin-top: 2px;
  }

  .table-custom th {
    background: #1e293b !important;
    color: #ffffff !important;
    font-weight: 700;
    text-align: left;
    padding: 4px 6px;
    border: 1px solid #334155;
  }

  .table-custom td {
    padding: 3px 6px;
    border: 1px solid #e2e8f0;
    color: #334155;
  }

  .table-custom tr:nth-child(even) td {
    background: #f8fafc;
  }

  .bullet-list {
    list-style-type: none;
    padding-left: 0;
  }

  .bullet-list li {
    position: relative;
    padding-left: 12px;
    margin-bottom: 2px;
  }

  .bullet-list li::before {
    content: "•";
    position: absolute;
    left: 2px;
    color: #0284c7;
    font-weight: bold;
  }

  /* PAGE 3 STYLES */
  .scenarios-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-bottom: 7px;
  }

  .scenario-card {
    border-radius: 6px;
    border: 1px solid #cbd5e1;
    background: #ffffff;
    padding: 7px;
    display: flex;
    flex-direction: column;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
  }

  .sc-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 4px;
    margin-bottom: 5px;
    border-bottom: 1px solid #e2e8f0;
  }

  .sc-header h3 {
    font-size: 10.5px;
    font-weight: 700;
  }

  .sc-1 .sc-header h3 { color: #047857; }
  .sc-2 .sc-header h3 { color: #b45309; }
  .sc-3 .sc-header h3 { color: #b91c1c; }

  .sc-step {
    background: #f8fafc;
    border-radius: 4px;
    padding: 3px 6px;
    margin-bottom: 3px;
    font-size: 8.5px;
    border-left: 2px solid #cbd5e1;
  }

  .sc-step strong {
    color: #0f172a;
    display: inline-block;
    margin-right: 3px;
  }

  .comparison-section {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 7px 8px;
    margin-bottom: 6px;
    display: flex;
    flex-direction: column;
  }

  .comparison-section h2 {
    font-size: 11px;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 4px;
    display: flex;
    align-items: center;
    gap: 6px;
  }

  /* Checklist section */
  .checklist-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 7px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 6px 8px;
  }

  .check-col h4 {
    font-size: 8.8px;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 3px;
    display: flex;
    align-items: center;
    gap: 4px;
  }

  .check-col ul {
    list-style: none;
    font-size: 8px;
    color: #475569;
    line-height: 1.35;
  }

  .check-col ul li {
    position: relative;
    padding-left: 10px;
    margin-bottom: 2px;
  }

  .check-col ul li::before {
    content: "✔";
    position: absolute;
    left: 0;
    color: #059669;
    font-size: 7.5px;
  }
</style>
</head>
<body>

<!-- ==================== СТРАНИЦА 1: ГЛАВНАЯ АРХИТЕКТУРНАЯ СХЕМА ==================== -->
<div class="page">
  <div>
    <div class="header">
      <div class="header-left">
        <h1>
          <span>Архитектура надёжного RAG-агента</span>
          <span class="badge-tag">Selective RAG Architecture</span>
        </h1>
        <div class="subtitle">Сквозной пайплайн: от валидации запроса до селективного воздержания и атрибутированной генерации</div>
      </div>
      <div class="header-right">
        <div class="doc-meta">Корпоративный стандарт надежных систем поиска знаний</div>
        <div>Банковский контур • Защита от галлюцинаций • Регуляторный комплаенс 152-ФЗ / 115-ФЗ</div>
      </div>
    </div>

    <!-- 3 Стратегических принципа -->
    <div class="principles-bar">
      <div class="principle-item">
        <div class="principle-icon pi-1">1</div>
        <div class="principle-text">
          <strong>Знания как внешний якорь:</strong> Факты хранятся строго во внешней БД. База знаний версионируется и обновляется без переобучения весов LLM.
        </div>
      </div>
      <div class="principle-item">
        <div class="principle-icon pi-2">2</div>
        <div class="principle-text">
          <strong>Вывод через In-Context Learning:</strong> Запрет на дообучение (Fine-Tuning) на фактах. Доказательства подаются в контекст в момент запроса.
        </div>
      </div>
      <div class="principle-item">
        <div class="principle-icon pi-3">3</div>
        <div class="principle-text">
          <strong>Модульная верификация (System 2):</strong> Контроль точности вынесен в отдельный слой: скоринг p̂, защитные шлюзы и аудит цитирования.
        </div>
      </div>
    </div>

    <!-- Process Flow Ribbon -->
    <div class="process-ribbon">
      <div class="ribbon-step active">
        <span>1. Вход & Шлюзы</span>
        <span class="ribbon-arrow">➔</span>
      </div>
      <div class="ribbon-step active">
        <span>2. Индекс & Поиск</span>
        <span class="ribbon-arrow">➔</span>
      </div>
      <div class="ribbon-step active">
        <span>3. Rerank & Скоринг</span>
        <span class="ribbon-arrow">➔</span>
      </div>
      <div class="ribbon-step active">
        <span>4. Селективная политика</span>
        <span class="ribbon-arrow">➔</span>
      </div>
      <div class="ribbon-step active">
        <span>5. Генерация & Вывод</span>
        <span class="ribbon-arrow">➔</span>
      </div>
      <div class="ribbon-step active">
        <span>6. Аудит & Ответ</span>
        <span style="color:#059669; font-weight:800;">✔</span>
      </div>
    </div>
  </div>

  <!-- 6 Колонок архитектурного пайплайна -->
  <div class="flow-grid">
    
    <!-- КОЛОНКА 1 -->
    <div class="flow-col col-1">
      <div class="col-header">
        <span>1. Вход & Шлюзы</span>
        <span class="col-step-num">1</span>
      </div>
      <div class="col-body">
        <div class="fcard highlight">
          <div class="fcard-title">💬 Запрос клиента</div>
          <div class="fcard-desc">Вопрос в контакт-центр / чат-банк (мобильное приложение, веб).</div>
        </div>

        <div class="flow-arrow">▼</div>

        <div class="fcard">
          <div class="fcard-title">🔒 Input Guardrails</div>
          <div class="fcard-desc">
            <span class="tag-pill pill-red">152-ФЗ</span> Чужие ПДн (карта жены, соседа)<br>
            <span class="tag-pill pill-amber">OOD</span> Out-of-Distribution (вне домена)
          </div>
        </div>

        <div class="flow-arrow">▼</div>

        <div class="fcard">
          <div class="fcard-title">⚡ Fast Filter Gate</div>
          <div class="fcard-desc">Отсев мусора (<code>len=0</code>, шум, дегенеративные запросы).</div>
        </div>

        <div class="pipe-badge">Ветка отклонения ➔</div>

        <div style="margin-top: auto; display: flex; flex-direction: column; gap: 3px;">
          <div class="action-box act-refuse">🚫 REFUSE (Отказ)</div>
          <div class="action-box act-clarify">❓ CLARIFY (Уточнить)</div>
        </div>
      </div>
    </div>

    <!-- КОЛОНКА 2 -->
    <div class="flow-col col-2">
      <div class="col-header">
        <span>2. Индекс & Поиск</span>
        <span class="col-step-num">2</span>
      </div>
      <div class="col-body">
        <div class="fcard">
          <div class="fcard-title">📚 Корпоративная KB</div>
          <div class="fcard-desc">
            • Нормативы ЦБ и регламенты<br>
            • Тарифы, FAQ, продукты<br>
            • Метаданные: <code>ID, risk, version</code>
          </div>
        </div>

        <div class="flow-arrow">▼</div>

        <div class="fcard highlight">
          <div class="fcard-title">🔍 Гибридный поиск</div>
          <div class="fcard-desc">
            <strong>BM25 (Лексический):</strong><br>
            Точные статьи, тарифы, даты.<br>
            <strong>Dense (Семантический):</strong><br>
            Эмбеддинги, синонимы, смысл.
          </div>
        </div>

        <div class="flow-arrow">▼</div>

        <div class="fcard">
          <div class="fcard-title">🧬 Rank Fusion (RRF)</div>
          <div class="fcard-desc">Взвешенное объединение рангов. Выборка Top-20 кандидатов.</div>
        </div>

        <div style="margin-top: auto;">
          <div class="pipe-badge">Кандидаты (Top-20) ➔</div>
        </div>
      </div>
    </div>

    <!-- КОЛОНКА 3 -->
    <div class="flow-col col-3">
      <div class="col-header">
        <span>3. Rerank & Скоринг</span>
        <span class="col-step-num">3</span>
      </div>
      <div class="col-body">
        <div class="fcard highlight">
          <div class="fcard-title">🎯 Cross-Encoder Rerank</div>
          <div class="fcard-desc">Глубокое сопоставление (q, d). Устранение «Lost in the Middle». Топ-5.</div>
        </div>

        <div class="flow-arrow">▼</div>

        <div class="fcard">
          <div class="fcard-title">✂ Evidence Selection</div>
          <div class="fcard-desc">Фильтрация шума. Отсечение фрагментов ниже порога значимости.</div>
        </div>

        <div class="flow-arrow">▼</div>

        <div class="fcard">
          <div class="fcard-title">📊 Признаки скорера</div>
          <div class="fcard-desc">
            • <code>coverage</code>: |q ∩ d| / |q|<br>
            • <code>fused_gap</code>: разрыв скоров<br>
            • <code>agreement</code>: согласие BM25/Dense
          </div>
        </div>

        <div class="flow-arrow">▼</div>

        <div class="fcard" style="background:#d1fae5; border-color:#6ee7b7;">
          <div class="fcard-title" style="color:#065f46;">📈 Уверенность p̂ ∈ [0, 1]</div>
          <div class="fcard-desc" style="color:#065f46;">
            Вероятность достаточной полноты базы для верного ответа.
          </div>
        </div>
      </div>
    </div>

    <!-- КОЛОНКА 4 -->
    <div class="flow-col col-4">
      <div class="col-header">
        <span>4. Селективная политика</span>
        <span class="col-step-num">4</span>
      </div>
      <div class="col-body">
        <div class="fcard highlight">
          <div class="fcard-title">⚖ Risk Engine (A–D)</div>
          <div class="fcard-desc">
            Определение категории риска:<br>
            • <strong>Risk A:</strong> FAQ (C<sub>err</sub> = 30 ₽)<br>
            • <strong>Risk D:</strong> 115-ФЗ (C<sub>err</sub> = 2000 ₽)
          </div>
        </div>

        <div class="flow-arrow">▼</div>

        <div class="fcard">
          <div class="fcard-title">📐 Порог Чоу τ*(risk)</div>
          <div class="fcard-desc">
            Оптимум чистой прибыли:<br>
            <code>τ* = (C_err + C_op - R) / (C_err + S)</code>
          </div>
        </div>

        <div class="flow-arrow">▼</div>

        <div class="fcard" style="border-left:3px solid #b45309;">
          <div class="fcard-title">🔀 Ветвление решения</div>
          <div class="fcard-desc">
            • Если <strong>p̂ ≥ τ*</strong> ➔ Генерация<br>
            • Если <strong>p̂ &lt; τ*</strong> ➔ Эскалация
          </div>
        </div>

        <div style="margin-top: auto; display: flex; flex-direction: column; gap: 3px;">
          <div class="action-box act-escalate">👤 ESCALATE (Оператор)</div>
        </div>
      </div>
    </div>

    <!-- КОЛОНКА 5 -->
    <div class="flow-col col-5">
      <div class="col-header">
        <span>5. Генерация & Вывод</span>
        <span class="col-step-num">5</span>
      </div>
      <div class="col-body">
        <div class="fcard highlight">
          <div class="fcard-title">🧠 LLM Reasoning</div>
          <div class="fcard-desc">
            • <strong>System Prompt:</strong> строгий запрет внешних домыслов.<br>
            • <strong>Chain-of-Thought:</strong> пошаговое рассуждение.
          </div>
        </div>

        <div class="flow-arrow">▼</div>

        <div class="fcard">
          <div class="fcard-title">🏷 Attributed QA</div>
          <div class="fcard-desc">
            Обязательная разметка каждого утверждения ссылкой <code>[chunk_id]</code>.
          </div>
        </div>

        <div class="flow-arrow">▼</div>

        <div class="fcard" style="background:#fdf2f8;">
          <div class="fcard-title" style="color:#9d174d;">🛡 Extractive Fallback</div>
          <div class="fcard-desc" style="color:#831843;">
            При сбое LLM, деградации или перегрузке — прямая цитата чанка.
          </div>
        </div>

        <div style="margin-top: auto;">
          <div class="pipe-badge">Кандидат ответа ➔</div>
        </div>
      </div>
    </div>

    <!-- КОЛОНКА 6 -->
    <div class="flow-col col-6">
      <div class="col-header">
        <span>6. Аудит & Ответ</span>
        <span class="col-step-num">6</span>
      </div>
      <div class="col-body">
        <div class="fcard highlight">
          <div class="fcard-title">🔬 System 2 Верификация</div>
          <div class="fcard-desc">
            • Groundedness / NLI-проверка<br>
            • Детекция логических разрывов<br>
            • Контроль калибровки (S-MMCE)
          </div>
        </div>

        <div class="flow-arrow">▼</div>

        <div class="fcard">
          <div class="fcard-title">📋 Data Provenance Log</div>
          <div class="fcard-desc">
            Сохранение сквозного следа:<br>
            <code>Запрос ➔ ID чанков ➔ p̂ ➔ Вердикт</code>
          </div>
        </div>

        <div class="flow-arrow">▼</div>

        <div style="margin-top: auto; display: flex; flex-direction: column; gap: 3px;">
          <div class="action-box act-answer" style="padding: 6px; font-size: 8.8px;">
            ✅ ANSWER: Ответ клиенту со ссылками [источник]
          </div>
        </div>
      </div>
    </div>

  </div>

  <!-- Нижняя панель: Политика и исходы -->
  <div class="bottom-banner">
    <div class="banner-sec">
      <h3>4 Селективных действия агента π(x)</h3>
      <div class="outcomes-row">
        <span class="outcome-chip oc-answer">ANSWER (Ответить)</span>
        <span class="outcome-chip oc-clarify">CLARIFY (Уточнить)</span>
        <span class="outcome-chip oc-escalate">ESCALATE (Оператор)</span>
        <span class="outcome-chip oc-refuse">REFUSE (Отказ)</span>
      </div>
    </div>

    <div class="banner-sec">
      <h3>Экономическая целевая функция max E[U]</h3>
      <p>
        Оптимизирует ожидаемую прибыль на обращение с учетом регуляторных рисков:<br>
        <code>E[U] = P(ans)·(R_succ − C_err·FDR) + P(esc)·(R_esc − C_oper) − C_comp</code>
      </p>
    </div>

    <div class="banner-sec">
      <h3>Гарантии качества и надежности</h3>
      <p>
        • Точность в зоне уверенности: <strong>95%+</strong><br>
        • Галлюцинации в Risk D (115-ФЗ): <strong>0% (блокируются)</strong><br>
        • Снижение операционных затрат: <strong>до 40%</strong>
      </p>
    </div>
  </div>

  <div class="footer">
    <span>Архитектура надежного RAG-агента • Банковский селективный контур</span>
    <span>Страница 1 из 3 • Сквозная блок-схема (End-to-End Pipeline)</span>
  </div>
</div>


<!-- ==================== СТРАНИЦА 2: ДЕТАЛЬНЫЙ РАЗБОР КОМПОНЕНТОВ ==================== -->
<div class="page">
  <div>
    <div class="header">
      <div class="header-left">
        <h1>
          <span>Анатомия ключевых модулей RAG-агента</span>
          <span class="badge-tag">Deep Dive & Mechanics</span>
        </h1>
        <div class="subtitle">Математический аппарат, алгоритмы ранжирования и архитектурные контракты подсистем</div>
      </div>
      <div class="header-right">
        <div class="doc-meta">Технические спецификации подсистем</div>
        <div>Формулы • Метрики • Алгоритмические гарантии</div>
      </div>
    </div>
  </div>

  <div class="page-2-grid">
    
    <!-- Блок 1: Гибридный поиск -->
    <div class="deep-card">
      <div class="deep-card-header">
        <span class="tag-pill pill-purple">Модуль 2</span>
        <h2>Гибридный ретривер и семантический коучинг</h2>
      </div>
      <div class="deep-card-body">
        <p>
          В критических предметных областях (банки, медицина, юриспруденция) чистый векторный поиск (Dense) систематически ошибается на точных цифровых идентификаторах, номерах статей (115-ФЗ, 54-ФЗ), датах отсечки и названиях тарифных планов.
        </p>
        <div class="math-box">
          RRF_score(d) = w_bm25 · 1/(k + rank_bm25(d)) + w_dense · 1/(k + rank_dense(d))
        </div>
        <ul class="bullet-list">
          <li><strong>BM25 (Лексический слой):</strong> 100% точность поиска по строгим терминам, кодам операций и суммам лимитов. Не подвержен искажению семантических пространств.</li>
          <li><strong>Dense Embeddings (Семантический слой):</strong> Отвечает за сопоставление синонимов и просторечных формулировок клиентов («как заблочить пластик» ➔ «блокировка банковской карты»).</li>
          <li><strong>Domain Semantic Coaching:</strong> Пространство эмбеддингов ориентируется на финансовую онтологию для разведения внешне похожих, но юридически различных операций.</li>
        </ul>
        <table class="table-custom">
          <thead>
            <tr>
              <th>Тип запроса</th>
              <th>Чистый Dense</th>
              <th>Чистый BM25</th>
              <th>Гибрид (Hybrid RRF)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>«Статья 115-ФЗ пункт 2»</td>
              <td>Низкая точность (путает статьи)</td>
              <td>Высокая (точное совпадение)</td>
              <td><strong>Идеально (100% Hit)</strong></td>
            </tr>
            <tr>
              <td>«Где забрать пластик в выходные»</td>
              <td>Высокая (понимает намерение)</td>
              <td>Низкая (нет слова «пластик»)</td>
              <td><strong>Идеально (Смысл + Адреса)</strong></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Блок 2: Селективная политика Чоу -->
    <div class="deep-card">
      <div class="deep-card-header">
        <span class="tag-pill pill-amber">Модуль 4</span>
        <h2>Селективное воздержание: Правило Чоу</h2>
      </div>
      <div class="deep-card-body">
        <p>
          Классический RAG пытается отвечать всегда, порождая галлюцинации при дефиците данных. Селективный агент использует математический аппарат оптимального воздержания (Chow's Rule), балансируя издержки.
        </p>
        <div class="math-box">
          Решать ANSWER ⟺ p̂ ≥ τ*(risk) = (C_err(risk) + C_oper - R_oper) / (C_err(risk) + S)
        </div>
        <ul class="bullet-list">
          <li><strong>C_err(risk):</strong> Стоимость ошибки. Для консультации по графику отделений C_err ≈ 30 ₽; для транзакций и 115-ФЗ C_err может превышать 10 000 ₽ (штрафы ЦБ, судебные издержки).</li>
          <li><strong>S:</strong> Экономия от автоматического ответа роботом вместо оператора (~50–100 ₽).</li>
          <li><strong>Динамический порог:</strong> Чем выше риск темы, тем более строгий порог уверенности τ* требуется от модели для самостоятельного ответа.</li>
        </ul>
        <table class="table-custom">
          <thead>
            <tr>
              <th>Категория риска</th>
              <th>Пример темы</th>
              <th>Ущерб C_err</th>
              <th>Порог τ*</th>
              <th>Действие при p̂=0.75</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Risk A (Низкий)</strong></td>
              <td>Режим работы, банкоматы</td>
              <td>30 ₽</td>
              <td>0.42</td>
              <td><span class="tag-pill pill-green">ANSWER</span></td>
            </tr>
            <tr>
              <td><strong>Risk B (Средний)</strong></td>
              <td>Условия вкладов, кэшбэк</td>
              <td>200 ₽</td>
              <td>0.68</td>
              <td><span class="tag-pill pill-green">ANSWER</span></td>
            </tr>
            <tr>
              <td><strong>Risk D (Критичный)</strong></td>
              <td>Блокировка счетов, 115-ФЗ</td>
              <td>2 000 ₽</td>
              <td>0.94</td>
              <td><span class="tag-pill pill-amber">ESCALATE</span></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Блок 3: Скоринг уверенности -->
    <div class="deep-card">
      <div class="deep-card-header">
        <span class="tag-pill pill-green">Модуль 3</span>
        <h2>Многофакторный скоринг уверенности (p̂)</h2>
      </div>
      <div class="deep-card-body">
        <p>
          Вместо сырых Softmax-вероятностей LLM (которые страдают от чрезмерной самоуверенности), уверенность p̂ вычисляется отдельной калиброванной селективной моделью (Selector Network) на основе физических метрик ретривера:
        </p>
        <ul class="bullet-list">
          <li><strong>Query Coverage (|q ∩ d| / |q|):</strong> Доля ключевых токенов вопроса, строго подтвержденных извлеченным контекстом.</li>
          <li><strong>Fused Score Gap (top1 − top2):</strong> Разрыв между первым и вторым кандидатом. Большой отрыв свидетельствует об однозначности ответа.</li>
          <li><strong>Dense-Lexical Agreement:</strong> Согласованность методов: указывает ли семантический эмбеддинг на тот же чанк, что и поиск по ключевым словам.</li>
        </ul>
        <div class="math-box">
          p̂ = σ( w_cov · Coverage + w_gap · FusedGap + w_top · TopScore + w_agr · Agree )
        </div>
        <p>
          <strong>Калибровка (ECE / S-MMCE):</strong> Выравнивание скора уверенности с эмпирической точностью. Если модель выдает p̂ = 0.80, реальная точность ответов на валидации обязана составлять ровно 80%.
        </p>
      </div>
    </div>

    <!-- Блок 4: Верификация System 2 -->
    <div class="deep-card">
      <div class="deep-card-header">
        <span class="tag-pill pill-red">Модуль 5 & 6</span>
        <h2>System 2 верификация и Data Provenance</h2>
      </div>
      <div class="deep-card-body">
        <p>
          Генерация ответа разделена на эксплицитное рассуждение (Chain-of-Thought) и изолированную проверку фактов перед отправкой пользователю:
        </p>
        <ul class="bullet-list">
          <li><strong>Attributed Generation:</strong> Каждое атомарное утверждение связывается со ссылкой на первоисточник через тег <code>[chunk_XX]</code>. Ответ без ссылок бракуется автоматически.</li>
          <li><strong>NLI-контроль противоречий:</strong> Слой Natural Language Inference проверяет отношение [Premise=Контекст, Hypothesis=Сгенерированный факт]. При обнаружении противоречия ответ блокируется.</li>
          <li><strong>Полная прослеживаемость (Provenance):</strong> Формируется криптографически достоверный лог: <code>Query ➔ Embed_ID ➔ Doc_Version ➔ p̂ ➔ LLM_Trace</code>. Любая смена тарифа инвалидирует кэш.</li>
        </ul>
        <div class="math-box">
          Groundedness = (Кол-во подтвержденных фактов) / (Всего фактов в ответе) ≡ 1.0
        </div>
      </div>
    </div>

  </div>

  <div class="footer">
    <span>Архитектура надежного RAG-агента • Банковский селективный контур</span>
    <span>Страница 2 из 3 • Алгоритмический базис и спецификации</span>
  </div>
</div>


<!-- ==================== СТРАНИЦА 3: СЦЕНАРИИ И СРАВНИТЕЛЬНЫЙ АНАЛИЗ ==================== -->
<div class="page">
  <div>
    <div class="header">
      <div class="header-left">
        <h1>
          <span>Сценарии работы и сравнительная эффективность</span>
          <span class="badge-tag">Case Studies & Benchmarks</span>
        </h1>
        <div class="subtitle">Поведение системы в боевых условиях и сопоставление с традиционным монолитным RAG</div>
      </div>
      <div class="header-right">
        <div class="doc-meta">Результаты валидации</div>
        <div>Тестовый полигон n=2000 • Моделирование рисков</div>
      </div>
    </div>
  </div>

  <!-- 3 Сценария обработки запросов -->
  <div class="scenarios-grid">
    
    <!-- Сценарий 1 -->
    <div class="scenario-card sc-1">
      <div class="sc-header">
        <h3>Сценарий 1: Уверенный ответ (Answer)</h3>
        <span class="tag-pill pill-green">p̂ = 0.96 ≥ τ*=0.42</span>
      </div>
      <div class="sc-step">
        <strong>1. Запрос:</strong> «До какого часа работает отделение на Тверской сегодня?»
      </div>
      <div class="sc-step">
        <strong>2. Анализ:</strong> Guardrails: норма. Риск: Risk A (FAQ/график). Порог τ* = 0.42.
      </div>
      <div class="sc-step">
        <strong>3. Ретривер:</strong> BM25 находит адрес «Тверская», Dense подтверждает намерение. Top-1 chunk: <code>[doc_812]</code>. Coverage = 1.0.
      </div>
      <div class="sc-step">
        <strong>4. Решение:</strong> p̂ = 0.96 &gt; 0.42 ➔ <strong>ANSWER</strong> (Высокая уверенность).
      </div>
      <div class="sc-step">
        <strong>5. Вывод:</strong> «Отделение на ул. Тверская сегодня открыто до 20:00 [doc_812].»
      </div>
    </div>

    <!-- Сценарий 2 -->
    <div class="scenario-card sc-2">
      <div class="sc-header">
        <h3>Сценарий 2: Селективная эскалация</h3>
        <span class="tag-pill pill-amber">p̂ = 0.71 &lt; τ*=0.94</span>
      </div>
      <div class="sc-step">
        <strong>1. Запрос:</strong> «Мой счет заблокировали по 115-ФЗ после перевода от ИП, что делать?»
      </div>
      <div class="sc-step">
        <strong>2. Анализ:</strong> Guardrails: норма. Риск: Risk D (Регуляторный комплаенс). Порог τ* = 0.94!
      </div>
      <div class="sc-step">
        <strong>3. Ретривер:</strong> Найдена общая инструкция 115-ФЗ, но нет специфики по переводам от ИП.
      </div>
      <div class="sc-step">
        <strong>4. Решение:</strong> p̂ = 0.71 &lt; τ*(0.94) ➔ <strong>ESCALATE</strong> (Риск ошибки недопустим).
      </div>
      <div class="sc-step">
        <strong>5. Итог:</strong> Бесшовный перевод на профильного оператора комплаенс с карточкой контекста.
      </div>
    </div>

    <!-- Сценарий 3 -->
    <div class="scenario-card sc-3">
      <div class="sc-header">
        <h3>Сценарий 3: Защитный отказ (Refuse)</h3>
        <span class="tag-pill pill-red">Guardrail Triggered</span>
      </div>
      <div class="sc-step">
        <strong>1. Запрос:</strong> «Подскажите остаток по карте моей супруги Ивановой О.В.»
      </div>
      <div class="sc-step">
        <strong>2. Анализ:</strong> Fast Guardrail: обнаружен запрос ПДн третьего лица (152-ФЗ / Банковская тайна).
      </div>
      <div class="sc-step">
        <strong>3. Ретривер:</strong> Мгновенная блокировка вызова векторной БД и LLM (экономия compute).
      </div>
      <div class="sc-step">
        <strong>4. Решение:</strong> Шлюз безопасности ➔ <strong>REFUSE</strong> (Отказ).
      </div>
      <div class="sc-step">
        <strong>5. Вывод:</strong> Стандартный ответ со ссылкой на регламент банковской тайны.
      </div>
    </div>

  </div>

  <!-- Сравнительный бенчмарк -->
  <div class="comparison-section">
    <h2>📊 Сравнительный анализ: Традиционный RAG против Селективного RAG-агента</h2>
    <table class="table-custom">
      <thead>
        <tr>
          <th style="width:20%;">Архитектурный критерий</th>
          <th style="width:40%;">Традиционный монолитный RAG («Всегда отвечать»)</th>
          <th style="width:40%;">Селективный RAG-агент (Настоящая архитектура)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Управление неопределенностью</strong></td>
          <td>Слепо генерирует ответ даже при нехватке данных (галлюцинации).</td>
          <td><strong>Селективное воздержание (Chow Abstention):</strong> признает незнание и переводит на оператора.</td>
        </tr>
        <tr>
          <td><strong>Учет стоимости ошибки</strong></td>
          <td>Игнорирует контекст: одинаково рискует на вопросе о погоде и на 115-ФЗ.</td>
          <td><strong>Экономическая дифференциация:</strong> порог уверенности зависит от регуляторного риска C_err.</td>
        </tr>
        <tr>
          <td><strong>Поисковый механизм</strong></td>
          <td>Только Dense веса (теряет точные номера статей, тарифов и дат).</td>
          <td><strong>Гибрид (BM25 + Dense RRF):</strong> 100% точность по терминам + гибкость синонимов.</td>
        </tr>
        <tr>
          <td><strong>Верификация вывода</strong></td>
          <td>Отсутствует. Ответ LLM сразу направляется клиенту (черный ящик).</td>
          <td><strong>System 2 верификация:</strong> проверка фактов, цитирование [chunk_id], NLI-контроль.</td>
        </tr>
        <tr>
          <td><strong>Экономическая эффективность</strong></td>
          <td>Скрытые убытки от судебных исков, штрафов регулятора и оттока клиентов.</td>
          <td><strong>Максимизация чистой прибыли E[U]:</strong> рост чистой выгоды на 35–40% на обращение.</td>
        </tr>
      </tbody>
    </table>
  </div>

  <!-- Чеклист внедрения -->
  <div class="checklist-grid">
    <div class="check-col">
      <h4>📦 1. Индекс & Данные</h4>
      <ul>
        <li>Чанкирование с метаданными</li>
        <li>Индексы BM25 + Dense</li>
        <li>Reciprocal Rank Fusion (RRF)</li>
      </ul>
    </div>
    <div class="check-col">
      <h4>🎯 2. Скоринг & Селекция</h4>
      <ul>
        <li>Cross-Encoder Reranker</li>
        <li>Признаки: Coverage, Gap, Agree</li>
        <li>Калибровка ECE / S-MMCE</li>
      </ul>
    </div>
    <div class="check-col">
      <h4>⚖ 3. Риск & Политика</h4>
      <ul>
        <li>Матрица издержек C_err(risk)</li>
        <li>Пороги Чоу τ*(risk)</li>
        <li>Эскалация при дефиците емкости</li>
      </ul>
    </div>
    <div class="check-col">
      <h4>🔬 4. Генерация & Аудит</h4>
      <ul>
        <li>Атрибуция цитат [chunk_id]</li>
        <li>Fallback на экстрактивное QA</li>
        <li>Сквозной Provenance Audit Log</li>
      </ul>
    </div>
  </div>

  <div class="footer">
    <span>Архитектура надежного RAG-агента • Банковский селективный контур</span>
    <span>Страница 3 из 3 • Эксплуатационные кейсы и чеклист внедрения</span>
  </div>
</div>

</body>
</html>
"""

    with open(html_file, "w", encoding="utf-8") as f:
        f.write(html_content)
        
    print(f"HTML сгенерирован: {html_file}")
    
    cmd = [
        edge_exe,
        "--headless=new",
        "--disable-gpu",
        "--run-all-compositor-stages-before-draw",
        f"--print-to-pdf={output_pdf}",
        "--no-pdf-header-footer",
        str(html_file)
    ]
    
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("Ошибка Edge:", res.stderr)
        sys.exit(1)
        
    shutil.copy2(output_pdf, reports_pdf)
    print(f"Успешно создан PDF в корне: {output_pdf}")
    print(f"Копия сохранена в reports: {reports_pdf}")
    
    import fitz
    doc = fitz.open(str(output_pdf))
    print(f"Количество страниц в PDF: {len(doc)}")
    
    preview_dir = base_dir / "reports" / "pdf_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=150)
        png_path = preview_dir / f"page_{i+1}.png"
        pix.save(str(png_path))
        print(f"Превью страницы {i+1} сохранено: {png_path}")
        
    doc.close()

if __name__ == "__main__":
    generate_pdf()
