"""Physical controller regression with explicit sensor doubles, NOT live perception validation."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from soarm.training.common import ROOT
from soarm.control.vision_expert import VisionExpert
import numpy as np

class FixtureObserver:
    source='test_fixture_NOT_live_vision'
    def __init__(self,cube_delta):self.delta=np.array(cube_delta);self.events=[]
    def observe(self,camera,required):
        cube=np.r_[np.array([.22,0])+self.delta,.0425]
        poses={'cube':{'center_world':cube.tolist(),'top_z_m':.055,'yaw_rad':0.,'detector_confidence':None},
               'box':{'center_world':[.22,.09,.03],'rim_z_m':.048,'yaw_rad':0.,'detector_confidence':None}}
        return {k:poses[k] for k in required}
    def features(self,t):return np.zeros(14,np.float32)


def main():
    results=[]
    for delta in [(0.,0.),(.001,0.),(-.001,.001)]:
        task=VisionExpert(FixtureObserver(delta),cube_delta=delta)
        try:r=task.run_vision()
        except Exception as error:r={'success':False,'error':f'{type(error).__name__}: {error}','trace':task.trace}
        r['initial_delta_m']=list(delta);results.append(r)
        print('Mechanics fixture',delta,'success',r['success'],r.get('error',''),flush=True)
    report={'scope':'Mechanical controller with synthetic stationary sensor doubles only',
            'live_vision_verified':False,'trainable_action_episodes':0,'passed':all(r['success'] for r in results),'results':results}
    (ROOT/'artifacts/control/mechanics-fixture-report.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
