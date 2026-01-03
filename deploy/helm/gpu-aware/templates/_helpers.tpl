{{/*
Expand the name of the chart.
*/}}
{{- define "gpu-aware.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "gpu-aware.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Create chart name and version as used by the chart label.
*/}}
{{- define "gpu-aware.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels
*/}}
{{- define "gpu-aware.labels" -}}
helm.sh/chart: {{ include "gpu-aware.chart" . }}
{{ include "gpu-aware.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels
*/}}
{{- define "gpu-aware.selectorLabels" -}}
app.kubernetes.io/name: {{ include "gpu-aware.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/*
Coordinator labels
*/}}
{{- define "gpu-aware.coordinator.labels" -}}
{{ include "gpu-aware.labels" . }}
app.kubernetes.io/component: coordinator
{{- end }}

{{/*
Coordinator selector labels
*/}}
{{- define "gpu-aware.coordinator.selectorLabels" -}}
{{ include "gpu-aware.selectorLabels" . }}
app.kubernetes.io/component: coordinator
{{- end }}

{{/*
Agent labels
*/}}
{{- define "gpu-aware.agent.labels" -}}
{{ include "gpu-aware.labels" . }}
app.kubernetes.io/component: agent
{{- end }}

{{/*
Agent selector labels
*/}}
{{- define "gpu-aware.agent.selectorLabels" -}}
{{ include "gpu-aware.selectorLabels" . }}
app.kubernetes.io/component: agent
{{- end }}

{{/*
Create the coordinator headless service name
*/}}
{{- define "gpu-aware.coordinator.headlessServiceName" -}}
{{ include "gpu-aware.fullname" . }}-coordinator-headless
{{- end }}

{{/*
Log level configuration
*/}}
{{- define "gpu-aware.logLevel" -}}
{{- if .Values.logging.filter }}
{{- .Values.logging.filter }}
{{- else }}
{{- .Values.logging.level }}
{{- end }}
{{- end }}
