'use client';

import { useEffect, useRef, useState } from 'react';
import * as Collapsible from '@radix-ui/react-collapsible';
import { ChevronDown, Loader2, RotateCcw, Send, Settings2, Sparkles, ServerCog } from 'lucide-react';
import { Button } from '@/components/ui/Button';
import { useLocale } from '@/context/LocaleContext';
import { MarkdownContent } from '@/components/workspace/MarkdownContent';
import { getSampleTests, getSolutionCode } from '@/lib/problemContext';
import { useProblemStore } from '@/store/problemStore';
import type { Problem, AiHelpRequest, AiHelpResponse, AiHelpTurn } from '@/lib/types';

const STORAGE_KEY = 'ai_help_config';
const CUSTOM_PROMPT_STORAGE_KEY = 'ai_help_custom_prompt';

interface AIHelpTabProps {
  problem: Problem;
}

export function AIHelpTab({ problem }: AIHelpTabProps) {
  const { locale, t } = useLocale();
  const hasLoadedConfig = useRef(false);
  const [serverConfigured, setServerConfigured] = useState(false);
  const [followUp, setFollowUp] = useState('');
  const {
    currentCode,
    aiHelpConfig, setAiHelpConfig,
    aiHelpConfigOpen, setAiHelpConfigOpen,
    aiHelpCustomPrompt, setAiHelpCustomPrompt,
    aiHelpThread, setAiHelpThread,
    aiHelpError, setAiHelpError,
    aiHelpLoading, setAiHelpLoading,
  } = useProblemStore();

  useEffect(() => {
    const saved = localStorage.getItem(STORAGE_KEY);
    hasLoadedConfig.current = true;
    if (!saved) return;
    try {
      const parsed = JSON.parse(saved) as Partial<typeof aiHelpConfig>;
      setAiHelpConfig({ baseUrl: parsed.baseUrl ?? '', apiKey: parsed.apiKey ?? '', model: parsed.model ?? '' });
    } catch {}
    const savedPrompt = localStorage.getItem(CUSTOM_PROMPT_STORAGE_KEY);
    if (savedPrompt !== null) setAiHelpCustomPrompt(savedPrompt);
  }, [setAiHelpConfig, setAiHelpCustomPrompt]);

  useEffect(() => {
    if (!hasLoadedConfig.current) return;
    const { baseUrl, apiKey, model } = aiHelpConfig;
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ baseUrl, apiKey, model }));
  }, [aiHelpConfig.baseUrl, aiHelpConfig.apiKey, aiHelpConfig.model]);

  useEffect(() => {
    if (!hasLoadedConfig.current) return;
    localStorage.setItem(CUSTOM_PROMPT_STORAGE_KEY, aiHelpCustomPrompt);
  }, [aiHelpCustomPrompt]);

  useEffect(() => {
    fetch('/api/ai-help/status')
      .then((r) => r.json())
      .then((d: { configured: boolean }) => setServerConfigured(d.configured))
      .catch(() => setServerConfigured(false));
  }, []);

  /** Ask the model; with `history`, `question` continues that conversation. Returns whether it answered. */
  const ask = async (question: string, history: AiHelpTurn[]): Promise<boolean> => {
    if (!serverConfigured && (!aiHelpConfig.baseUrl.trim() || !aiHelpConfig.apiKey.trim() || !aiHelpConfig.model.trim())) {
      setAiHelpError(t('aiHelpMissingConfig'));
      return false;
    }
    setAiHelpLoading(true);
    setAiHelpError(null);
    try {
      const description = locale === 'zh' ? problem.descriptionZh : problem.descriptionEn;
      const solutionCode = getSolutionCode(problem.id);
      const sampleTests = getSampleTests(problem);
      const body: AiHelpRequest = {
        problemId: problem.id,
        problemTitle: problem.title,
        functionName: problem.functionName,
        description,
        solutionCode: solutionCode || '',
        sampleTests,
        customPrompt: question || undefined,
        userCode: aiHelpConfig.includeUserCode !== false ? currentCode : undefined,
        locale,
        config: { baseUrl: aiHelpConfig.baseUrl, apiKey: aiHelpConfig.apiKey, model: aiHelpConfig.model },
        history,
      };
      const res = await fetch('/api/ai-help', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      if (!res.ok) throw new Error(`${res.status}`);
      const data: AiHelpResponse = await res.json();
      setAiHelpThread([...history, { question, answer: data.guidance }]);
      return true;
    } catch {
      setAiHelpError(t('aiHelpRequestFailed'));
      return false;
    } finally {
      setAiHelpLoading(false);
    }
  };

  const handleGenerate = () => {
    setAiHelpThread([]);
    void ask(aiHelpCustomPrompt.trim(), []);
  };

  const handleFollowUp = async () => {
    if (aiHelpLoading) return;
    if (await ask(followUp.trim(), aiHelpThread)) setFollowUp('');
  };

  const inputStyle = {
    background: 'var(--bg-elev)',
    border: '1px solid var(--line)',
  };

  return (
    <div className="p-4 space-y-4 overflow-y-auto h-full">
      <div className="text-xs text-text-3 flex items-center gap-1.5">
        <Sparkles className="w-3.5 h-3.5" />
        {t('aiHelpSafetyNote')}
      </div>

      <div className="space-y-3">
        <label className="block space-y-1">
          <span className="text-xs font-medium text-text-2">{t('aiHelpCustomPrompt')}</span>
          <textarea
            value={aiHelpCustomPrompt}
            onChange={(e) => setAiHelpCustomPrompt(e.target.value)}
            className="w-full rounded-lg px-3 py-2 text-sm text-text outline-none resize-none"
            style={inputStyle}
            rows={2}
            placeholder={t('aiHelpCustomPromptPlaceholder')}
          />
        </label>

        <label className="flex items-center gap-2 text-sm text-text-2">
          <input
            type="checkbox"
            checked={aiHelpConfig.includeUserCode !== false}
            onChange={(e) => setAiHelpConfig({ includeUserCode: e.target.checked })}
            className="accent-[var(--accent)]"
          />
          {t('aiHelpIncludeCode')}
        </label>

        <Button onClick={handleGenerate} disabled={aiHelpLoading} className="w-full">
          {aiHelpLoading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
          {aiHelpLoading ? t('aiHelpGenerating') : t('aiHelpGenerate')}
        </Button>

        {serverConfigured && (
          <div className="flex items-center gap-1.5 text-xs text-text-3">
            <ServerCog className="w-3.5 h-3.5" />
            {t('aiHelpServerConfigured')}
          </div>
        )}

        <Collapsible.Root open={aiHelpConfigOpen} onOpenChange={setAiHelpConfigOpen}>
          <Collapsible.Trigger className="flex items-center gap-1.5 text-xs text-text-3 hover:text-text-2 transition-colors cursor-pointer">
            <Settings2 className="w-3.5 h-3.5" />
            {aiHelpConfigOpen ? t('aiHelpHideConfig') : t('aiHelpShowConfig')}
            <ChevronDown className={`w-3 h-3 transition-transform ${aiHelpConfigOpen ? 'rotate-180' : ''}`} />
          </Collapsible.Trigger>
          <Collapsible.Content className="mt-3 space-y-3">
            {!serverConfigured && (
              <>
                <label className="block space-y-1">
                  <span className="text-xs font-medium text-text-2">{t('aiHelpBaseUrl')}</span>
                  <input
                    type="text"
                    value={aiHelpConfig.baseUrl}
                    onChange={(e) => setAiHelpConfig({ baseUrl: e.target.value })}
                    className="w-full rounded-lg px-3 py-2 text-sm text-text outline-none"
                    style={inputStyle}
                    placeholder="https://api.openai.com/v1"
                  />
                </label>
                <label className="block space-y-1">
                  <span className="text-xs font-medium text-text-2">{t('aiHelpApiKey')}</span>
                  <input
                    type="password"
                    value={aiHelpConfig.apiKey}
                    onChange={(e) => setAiHelpConfig({ apiKey: e.target.value })}
                    className="w-full rounded-lg px-3 py-2 text-sm text-text outline-none"
                    style={inputStyle}
                    placeholder="sk-..."
                  />
                </label>
                <label className="block space-y-1">
                  <span className="text-xs font-medium text-text-2">{t('aiHelpModel')}</span>
                  <input
                    type="text"
                    value={aiHelpConfig.model}
                    onChange={(e) => setAiHelpConfig({ model: e.target.value })}
                    className="w-full rounded-lg px-3 py-2 text-sm text-text outline-none"
                    style={inputStyle}
                    placeholder="gpt-4o-mini"
                  />
                </label>
              </>
            )}
          </Collapsible.Content>
        </Collapsible.Root>
      </div>

      {aiHelpThread.map((turn, i) => (
        <div key={i} className="space-y-2">
          {i > 0 && turn.question && (
            <div className="ml-8 rounded-xl px-3 py-2 text-sm text-text-2 whitespace-pre-wrap" style={{ background: 'color-mix(in oklab, var(--accent) 8%, var(--bg-elev))' }}>
              <div className="mb-1 text-xs font-medium text-text-3">{t('aiHelpYou')}</div>
              {turn.question}
            </div>
          )}
          <div className="rounded-xl px-4 py-4" style={{ border: '1px solid var(--line)', background: 'var(--bg-elev)' }}>
            {i === 0 && <div className="mb-2 text-xs font-medium uppercase tracking-wide text-text-3">{t('aiHelpResponseTitle')}</div>}
            <div className="text-sm text-text-2"><MarkdownContent content={turn.answer} /></div>
          </div>
        </div>
      ))}

      {aiHelpError && (
        <div className="rounded-xl px-4 py-3 text-sm text-hard whitespace-pre-wrap" style={{ border: '1px solid color-mix(in oklab, var(--hard) 20%, var(--line))', background: 'color-mix(in oklab, var(--hard) 5%, var(--bg-elev))' }}>
          {aiHelpError}
        </div>
      )}

      {aiHelpThread.length > 0 ? (
        <div className="space-y-2">
          <label className="block space-y-1">
            <span className="text-xs font-medium text-text-2">{t('aiHelpFollowUp')}</span>
            <textarea
              value={followUp}
              onChange={(e) => setFollowUp(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                  e.preventDefault();
                  void handleFollowUp();
                }
              }}
              className="w-full rounded-lg px-3 py-2 text-sm text-text outline-none resize-none"
              style={inputStyle}
              rows={2}
              placeholder={t('aiHelpFollowUpPlaceholder')}
            />
          </label>
          <div className="flex gap-2">
            <Button onClick={() => void handleFollowUp()} disabled={aiHelpLoading || !followUp.trim()} className="flex-1">
              {aiHelpLoading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Send className="w-3.5 h-3.5" />}
              {aiHelpLoading ? t('aiHelpGenerating') : t('aiHelpSend')}
            </Button>
            <Button
              variant="secondary"
              onClick={() => {
                setAiHelpThread([]);
                setAiHelpError(null);
                setFollowUp('');
              }}
              disabled={aiHelpLoading}
            >
              <RotateCcw className="w-3.5 h-3.5" />
              {t('aiHelpNewChat')}
            </Button>
          </div>
        </div>
      ) : !aiHelpError && (
        <div className="rounded-xl px-4 py-6 text-sm text-text-3" style={{ border: '1px dashed var(--line)' }}>
          {t('aiHelpEmpty')}
        </div>
      )}
    </div>
  );
}
