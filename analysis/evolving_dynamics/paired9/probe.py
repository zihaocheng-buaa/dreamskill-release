import httpx, yaml
from pathlib import Path
from dreamskill_eval.experiment import Models
config=yaml.safe_load(Path(__file__).with_name("protocol.yaml").read_text())
models=Models.model_validate(config["models"])
for name,m in models.roles().items():
    url,token=m.resolve_endpoint()
    assert token and url
    print(name,m.model,m.thinking,m.reasoning_effort, m.max_completion_tokens, "loopback" if "127.0.0.1" in url else "remote")
j=models.rubric_check
assert j.reasoning_effort=="high" and url=="http://127.0.0.1:18418/v1"
with httpx.Client(trust_env=False,headers={"Authorization": "Bearer "+token},timeout=100) as c:
    r=c.get(url+"/models")
    assert j.model in [a['id'] for a in r.json()['data']]
    response=c.post(url+"/chat/completions",json=dict(model=j.model,max_tokens=j.max_completion_tokens,reasoning_effort="high",**j.sampling_body(),messages=[dict(role="user",content="Return the integer 7 in the field value.")],response_format=dict(type="json_schema",json_schema=dict(name='Check',strict=True,schema={'type':'object','properties':{'value':{'type':'integer'}},'required':['value'],'additionalProperties':False}))))
    print('Qwen4',response.status_code)
    response.raise_for_status()
    import json
    data=response.json()
    print(data["model"],data["usage"]["completion_tokens"],data['choices'][0]['finish_reason'])
    assert data["model"]==j.model and json.loads(data["choices"][0]["message"]["content"])=={"value":7}
