from stats import *
images,A,shared,stats=load()
rows=[]
for v in V:
 for i in [0,5,9,12]:
  for k in range(len(A[v,1][i])):
   arr=np.array([A[v,n][i][k][:2] for n in F])*[1920,1080]
   d=np.linalg.norm(np.diff(arr,axis=0),axis=1)
   rows.append([v,i,k+1,*np.round([*arr[0],*arr[-1],np.linalg.norm(arr[0]-arr[-1]),max(d),*np.ptp(arr,axis=0)],2)])
   print(rows[-1])
 print('unique images',len(set(images[v,n][0] for n in F)))
save('shared_id_motion','camera id file_order x1 y1 x100 y100 net_px max_step_px x_range_px y_range_px',rows)
print(Counter((r['camera'],r['id']) for r in csv.DictReader((S/'abnormal_annotations.csv').open())))
print('zero',[(n,A['c002',n][0]) for n in [1,2]])
