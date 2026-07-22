print("Pred_BPM before rules: ", ds["Pred_BPM"].sum())
if day < 11: # 7th rule
    print("Applying 7th Rule......")
    for i in range(len(ds)):
        if ds.loc[i,'Pred/APO'] > 2:
            ds.loc[i,'Pred'] = 2 * ds.loc[i,'APO']
            ds.loc[i,'Block 1 Vol/Pred'] = ds.loc[i, 'Block 1 Vol'] / ds.loc[i, 'Pred']
            ds.loc[i,'Pred/APO'] = ds.loc[i, 'Pred'] / ds.loc[i, 'APO']
            ds.loc[i,'Pred_BPM'] = ds.loc[i,'Pred'] * ds.loc[i,'index_rate']
    #         print(ds.loc[i,:])

    for i in range(len(ds)):
        if ds.loc[i,'Block 1 Vol/Pred'] > 0.4:
            ds.loc[i,'Pred'] = 2 * ds.loc[i,'Block 1 Vol']
            ds.loc[i,'Block 1 Vol/Pred'] = ds.loc[i, 'Block 1 Vol'] / ds.loc[i, 'Pred']
            ds.loc[i,'Pred/APO'] = ds.loc[i, 'Pred'] / ds.loc[i, 'APO']
            ds.loc[i,'Pred_BPM'] = ds.loc[i,'Pred'] * ds.loc[i,'index_rate']
    #         print(ds.loc[i,:])

    for i in range(len(ds)):
        if ds.loc[i,'Block 1 Vol'] > 0 and ds.loc[i,'Pred'] == 0:
            ds.loc[i,'Pred'] = 2 * ds.loc[i,'Block 1 Vol']
            ds.loc[i,'Block 1 Vol/Pred'] = ds.loc[i, 'Block 1 Vol'] / ds.loc[i, 'Pred']
            ds.loc[i,'Pred/APO'] = ds.loc[i, 'Pred'] / ds.loc[i, 'APO']
            ds.loc[i,'Pred_BPM'] = ds.loc[i,'Pred'] * ds.loc[i,'index_rate']
    #         print(ds.loc[i,:])
    
elif day < 21: # 11th rule
    print("Applying 11th Rule.........")
    for i in range(len(ds)):
        if ds.loc[i,'Pred/APO'] > 2:
            ds.loc[i,'Pred'] = 2 * ds.loc[i,'APO']
            ds.loc[i,'Block 1 Vol/Pred'] = ds.loc[i, 'Block 1 Vol'] / ds.loc[i, 'Pred']
            ds.loc[i,'Pred/APO'] = ds.loc[i, 'Pred'] / ds.loc[i, 'APO']
            ds.loc[i,'Pred_BPM'] = ds.loc[i,'Pred'] * ds.loc[i,'index_rate']
#             print(ds.loc[i,:])

    for i in range(len(ds)):
        if ds.loc[i,'Block 1 Vol/Pred'] > 0.5:
            ds.loc[i,'Pred'] = 2 * ds.loc[i,'Block 1 Vol']
            ds.loc[i,'Block 1 Vol/Pred'] = ds.loc[i, 'Block 1 Vol'] / ds.loc[i, 'Pred']
            ds.loc[i,'Pred/APO'] = ds.loc[i, 'Pred'] / ds.loc[i, 'APO']
            ds.loc[i,'Pred_BPM'] = ds.loc[i,'Pred'] * ds.loc[i,'index_rate']
#             print(ds.loc[i,:])

    for i in range(len(ds)):
        if ds.loc[i,'Pred/APO'] > 0.9 and ds.loc[i,'Block 1 Vol/APO'] < 0.1:
            ds.loc[i,'Pred'] = 0.9 * ds.loc[i,'APO']
            ds.loc[i,'Block 1 Vol/Pred'] = ds.loc[i, 'Block 1 Vol'] / ds.loc[i, 'Pred']
            ds.loc[i,'Pred/APO'] = ds.loc[i, 'Pred'] / ds.loc[i, 'APO']
            ds.loc[i,'Pred_BPM'] = ds.loc[i,'Pred'] * ds.loc[i,'index_rate']
#             print(ds.loc[i,:])

    for i in range(len(ds)):
        if ds.loc[i,'Block 1 Vol'] > 0 and ds.loc[i,'Pred'] == 0:
            ds.loc[i,'Pred'] = 2 * ds.loc[i,'Block 1 Vol']
            ds.loc[i,'Block 1 Vol/Pred'] = ds.loc[i, 'Block 1 Vol'] / ds.loc[i, 'Pred']
            ds.loc[i,'Pred/APO'] = ds.loc[i, 'Pred'] / ds.loc[i, 'APO']
            ds.loc[i,'Pred_BPM'] = ds.loc[i,'Pred'] * ds.loc[i,'index_rate']
#             print(ds.loc[i,:])
            

elif day >= 21:
    print("Applying 21st Rule..........")
    for i in range(len(ds)):
        if ds.loc[i,'Pred/APO'] > 2:
            ds.loc[i,'Pred'] = 2 * ds.loc[i,'APO']
            ds.loc[i,'Block 1 Vol/Pred'] = ds.loc[i, 'Block 1 Vol'] / ds.loc[i, 'Pred']
            ds.loc[i,'Pred/APO'] = ds.loc[i, 'Pred'] / ds.loc[i, 'APO']
            ds.loc[i,'Pred_BPM'] = ds.loc[i,'Pred'] * ds.loc[i,'index_rate']
#             print(ds.loc[i,:])

    for i in range(len(ds)):
        if ds.loc[i,'Block 1 Vol/Pred'] > 0.8:
            ds.loc[i,'Pred'] = 1.3 * ds.loc[i,'Block 1 Vol']
            ds.loc[i,'Block 1 Vol/Pred'] = ds.loc[i, 'Block 1 Vol'] / ds.loc[i, 'Pred']
            ds.loc[i,'Pred/APO'] = ds.loc[i, 'Pred'] / ds.loc[i, 'APO']
            ds.loc[i,'Pred_BPM'] = ds.loc[i,'Pred'] * ds.loc[i,'index_rate']
#             print(ds.loc[i,:])

    for i in range(len(ds)):
        if ds.loc[i,'Block 1 Vol'] > 0 and ds.loc[i,'Pred'] == 0:
            ds.loc[i,'Pred'] = 1.3 * ds.loc[i,'Block 1 Vol']
            ds.loc[i,'Block 1 Vol/Pred'] = ds.loc[i, 'Block 1 Vol'] / ds.loc[i, 'Pred']
            ds.loc[i,'Pred/APO'] = ds.loc[i, 'Pred'] / ds.loc[i, 'APO']
            ds.loc[i,'Pred_BPM'] = ds.loc[i,'Pred'] * ds.loc[i,'index_rate']
# #             print(ds.loc[i,:])

    for i in range(len(ds)):
        if ds.loc[i,'Pred/APO'] > 0.8 and ds.loc[i,'Block 1 Vol/APO'] < 0.2:
            ds.loc[i,'Pred'] = 0.8 * ds.loc[i,'APO']
            ds.loc[i,'Block 1 Vol/Pred'] = ds.loc[i, 'Block 1 Vol'] / ds.loc[i, 'Pred']
            ds.loc[i,'Pred/APO'] = ds.loc[i, 'Pred'] / ds.loc[i, 'APO']
            ds.loc[i,'Pred_BPM'] = ds.loc[i,'Pred'] * ds.loc[i,'index_rate']
#             print(ds.loc[i,:])

print("Rules applied...............")
print("Pred_BPM after rules: ", ds["Pred_BPM"].sum())