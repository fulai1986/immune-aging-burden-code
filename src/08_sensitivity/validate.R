args=commandArgs(TRUE)
a=readLines('compute.R')
a=a[1:(which(grepl('^u=parallel',a))-1)]
a=sub(' i=d\\$IAA_group', ' ids=order(rowSums(x),decreasing=TRUE)[seq(30,3700,by=30)]; x=x[ids,];g=g[ids,]; i=d$IAA_group',a)
a=a[!grepl("file.exists|saveRDS",a)]
eval(parse(text=a))
print(system.file(package='edgeR'))
r=step('CD8 TEM')
saveRDS(r,paste0('numeric_',args[1],'.rds'))
