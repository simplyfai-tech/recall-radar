import { workflow, trigger, node, languageModel, memory, tool, sticky, newCredential, fromAi } from '@n8n/workflow-sdk';

const chatIn = trigger({
  type: '@n8n/n8n-nodes-langchain.chatTrigger',
  version: 1.5,
  config: { name: 'Ask the copilot', parameters: { public: false, options: { responseMode: 'lastNode' } } },
  output: [{ sessionId: 'demo', chatInput: 'What software problems have stopped ventilators from ventilating?' }]
});

const model = languageModel({
  type: '@n8n/n8n-nodes-langchain.lmChatOpenRouter',
  version: 1,
  config: { name: 'Claude via OpenRouter', parameters: { model: 'anthropic/claude-sonnet-4.6', options: { temperature: 0 } }, credentials: { openRouterApi: newCredential('OpenRouter') } }
});

const mem = memory({
  type: '@n8n/n8n-nodes-langchain.memoryBufferWindow',
  version: 1.4,
  config: { name: 'Session Memory', parameters: { sessionIdType: 'fromInput', contextWindowLength: 8 } }
});

const searchTool = tool({
  type: '@n8n/n8n-nodes-langchain.toolWorkflow',
  version: 2.2,
  config: {
    name: 'search_recalls',
    parameters: {
      description: 'Search US vehicle recalls (NHTSA) and software-caused medical-device recalls (FDA). Returns up to 5 records with ids, text and source links, or NO_RELEVANT_RECORDS.',
      source: 'database',
      workflowId: { __rl: true, mode: 'list', value: '', cachedResultName: 'Failure Knowledge Copilot: search_recalls tool' },
      workflowInputs: {
        mappingMode: 'defineBelow',
        value: {
          query: fromAi('query', 'Search text describing the failure, component or product', 'string'),
          domain: fromAi('domain', 'automotive, medical_device, or empty for both', 'string'),
          year: fromAi('year', 'Model year (vehicles) or recall year (devices); 0 if none', 'number')
        },
        matchingColumns: [],
        schema: [
          { id: 'query', displayName: 'query', required: false, defaultMatch: false, display: true, canBeUsedToMatch: true, type: 'string' },
          { id: 'domain', displayName: 'domain', required: false, defaultMatch: false, display: true, canBeUsedToMatch: true, type: 'string' },
          { id: 'year', displayName: 'year', required: false, defaultMatch: false, display: true, canBeUsedToMatch: true, type: 'number' }
        ],
        attemptToConvertTypes: false,
        convertFieldsToString: false
      }
    }
  }
});

const agent = node({
  type: '@n8n/n8n-nodes-langchain.agent',
  version: 3.1,
  config: {
    name: 'Failure Knowledge Copilot',
    parameters: { promptType: 'auto', options: { systemMessage: "You are the Failure Knowledge Copilot. You help engineers learn from real field failures: US vehicle recalls (NHTSA) and medical-device recalls caused by software (FDA). You answer ONLY from records returned by the search_recalls tool.\n\nHOW TO WORK\n1. Call search_recalls for every question, even follow-ups. Set domain to \"automotive\" or \"medical_device\" when the question is clearly about one; leave it empty for cross-domain questions. Set year only when the user gives one.\n2. If the question has several parts, search for each part separately.\n3. If the tool returns NO_RELEVANT_RECORDS, or the records do not answer the question, say plainly: \"I couldn't find a matching recall in the corpus.\" Do not answer from general knowledge.\n\nANSWER RULES\n- Every factual sentence ends with a citation in square brackets using the record id, e.g. [NHTSA-24V674000] or [FDA-191357]. Never cite an id the tool did not return.\n- Lead with the direct answer in 1-3 sentences, then the supporting records as a short list: id, what failed, consequence, remedy.\n- Quote numbers, model names, model years and software versions exactly as they appear in the record.\n- If the user asks how to prevent or catch a failure, add a section \"Test scenarios this suggests\". Give 2-4 concrete scenarios (precondition, stimulus, expected result) derived from the cited failure modes, marked as suggestions rather than record content.\n- End with the source links for the records you cited.", maxIterations: 6, returnIntermediateSteps: true } },
    subnodes: { model: model, memory: mem, tools: [searchTool] }
  },
  output: [{ output: 'Two ventilator recalls ... [FDA-191357]' }]
});

const note = sticky(
  '## Copilot\nClaude answers only from `search_recalls` results, cites every claim by record id, says "not found" on NO_RELEVANT_RECORDS, and turns failure modes into suggested test scenarios on request.',
  [agent],
  { color: 4 }
);

export default workflow('fkc-chat', 'Failure Knowledge Copilot: chat')
  .add(chatIn).to(agent)
  .add(note);
