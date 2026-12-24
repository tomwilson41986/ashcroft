import sys; exec(open('rat.py').read().split("if __name__")[0])
o['fast']=rating(tau=.35,k0=.1,half=60.,cap=4.)[0]; o['slow']=rating(tau=.92,k0=.1,half=730.,cap=4.)[0]; o['resr']=rating(tau=.6,k0=.1,half=120.,cap=4.,res=1.)[0]
o[['market_id','selection_id','fast','slow','resr']].to_pickle('rat2.pkl')
