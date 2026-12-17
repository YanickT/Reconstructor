# Automatische Schichtanalyse für timm

Die Pipeline `tools/audit_timm.py` erstellt eine strukturelle Bestandsaufnahme aller
Architekturnamen aus `timm.list_models(include_tags=False)`. Vortrainierte
Gewichtsvarianten werden nicht doppelt analysiert; Modellgewichte werden nicht
heruntergeladen. Sie verändert keine vorhandenen Modell- oder Rekonstruktionsdateien.

## Vorbereitung und späterer Start

Die aktive Python-Umgebung benötigt die Projektabhängigkeiten sowie eine zu
PyTorch kompatible Installation von `timm` und `torchvision`. Die tatsächlich
verwendeten Versionen werden im Bericht dokumentiert. Für reproduzierbare Vergleiche
dieselben Versionen verwenden.

Vom Projektordner `/scratch/projects/Reconstructor` aus:

```bash
python -B tools/audit_timm.py
```

Dieser Befehl startet den Scan; er wurde bei der Implementierung NICHT ausgeführt.

Optionale Einschränkung für einen späteren kleinen Probelauf:

```bash
python -B tools/audit_timm.py --filter 'resnet*' --limit 3 --output audit_resnet
```

Standard: Meta-Gerät, 120 Sekunden Zeitlimit pro Modell, ein Prozess pro Modell,
keine Forward-Passes und kein Training. Modelle, deren Konstruktion auf dem
Meta-Gerät scheitert, werden als Fehler mit Begründung erfasst. Ein expliziter
CPU-Versuch ist möglich, beispielsweise für ein einzelnes betroffenes Modell:

```bash
python -B tools/audit_timm.py --filter resnet18 --device cpu --output audit_cpu
```

CPU-Konstruktion kann bei großen Modellen sehr viel RAM benötigen. Es gibt keinen
automatischen CPU-Fallback. Ein neuer Lauf benötigt einen leeren Ausgabeordner.

## Ergebnisse

- `audit_results/SUMMARY.md`: Übersicht nach Schichttyp und Anzahl betroffener Modelle.
- `audit_results/missing_layers.csv`: Fehlende/ungeklärte Schichtbehandlung samt Modellnamen.
- `audit_results/models.csv`: Status jedes Modells, einschließlich Fehlern und Timeouts.
- `audit_results/report.json`: vollständiges Schichtinventar mit Modulpfaden und Befunden.
- `audit_results/manifest.json`: genaue Modellliste, Version und Hash der Reconstructor-Implementierung.
- `audit_results/per_model/`: Einzelberichte und Prozesslogs.

Die Gesamtberichte werden nach jedem Modell aktualisiert. Bei Abbruch bleiben die
bereits fertiggestellten Ergebnisse erhalten. Es gibt keine automatische Wiederaufnahme.
Caches und temporäre Dateien liegen im Ausgabeordner innerhalb des Projekts.

## Interpretation

Die Erkennung folgt den aktuellen Routing-Typen in `get_conet_layout` und liest die
exakten Klassenfälle aus `get_reco_module`. Die Analyse inventarisiert auch
Untermodule, die Reconstructor wegen eines undurchsichtigen Elternblocks nicht
selbst erreicht. `reached_by_layout` unterscheidet diese Fälle. Gemeint ist die
strukturelle Erreichbarkeit; ein vorheriger Laufzeitfehler kann die tatsächliche
Verarbeitung früher stoppen. Geteilte Module werden pro registriertem Pfad gezählt.

| Befund | Bedeutung |
|---|---|
| `opaque_block` | Eigener Block wird nicht zerlegt, sondern landet im Aktivierungs-Fallback. |
| `unrecognized_layer` | Keine explizite Behandlung; auch Normierungs- oder Dropout-Schichten können hier erscheinen. |
| `exact_dispatch_missing` | `isinstance` erkennt eine Schichtfamilie, aber der exakte Klassendispatch besitzt keinen passenden Handler. |
| `explicitly_unimplemented` | Handler existiert, wirft aber ausdrücklich `NotImplementedError`. |
| `unsupported_padding` | String-Padding wird vom aktuellen Conv-Handler nicht unterstützt. |
| `fallback_only` | Konstruktion einer als Aktivierung behandelten Klasse ohne Argumente schlägt fehl. |
| `recognized_candidate` | Handler vorhanden; Formabhängigkeiten sind noch ungeprüft. |
| `activation_candidate` | Bekannte Aktivierung/Identity; Fallback ist kein Nachweis einer korrekten Inversen. |
| `recognized_container` | Sequential bzw. projektspezifischer Parallel-Container. |

Ein Modell mit `structural_candidate` ist **nicht als rekonstruierbar zertifiziert**.
Insbesondere bleiben funktionale Operationen im `forward` (Residualaddition,
Flatten/Reshape, Token-Anordnung, Pooling ohne eigenes Modul), Tensorformen,
Aktivierungsparameter, tatsächliche inverse Konstruktion und Rekonstruktionsqualität
ungeprüft. Ein unbekannter Typ bedeutet Prüf-/Anpassungsbedarf; nicht jede dieser
Schichten benötigt zwangsläufig eine eigene trainierbare Inverse.

Meta-Konstruktionsfehler und Timeouts sind technische Scanfehler, keine Belege für
fehlende Schichtunterstützung. Der Bericht trennt sie von den gefundenen Schichtlücken.

## Tests ohne Modellscan

```bash
python -B -m unittest discover -s tests -p 'test_audit_timm.py'
```

Diese Tests importieren weder timm noch Torch und konstruieren keine Modelle.
