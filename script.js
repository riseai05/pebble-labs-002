(function(){
  var sigs=[].slice.call(document.querySelectorAll('.sig'));
  var out=document.getElementById('out'),say=document.getElementById('say'),why=document.getElementById('why'),hear=document.getElementById('hear');
  var canSpeak='speechSynthesis' in window;
  function line(on){
    var list=on.slice(0,2).map(function(b){return b.dataset.say}).join(' and ');
    return list.charAt(0).toUpperCase()+list.slice(1)+'. Try three minutes away from the screen.';
  }
  function update(){
    var on=sigs.filter(function(b){return b.getAttribute('aria-pressed')==='true'});
    var speak=on.length>=2;
    out.classList.toggle('on',speak);
    say.textContent=speak?line(on):'Staying quiet.';
    why.textContent=speak?'Two or more signals agree, so the glasses would say this once.':on.length?'One signal is not enough to interrupt you.':'Turn on a signal to see what happens.';
    hear.hidden=!(speak&&canSpeak);
    if(!speak&&canSpeak)speechSynthesis.cancel();
  }
  sigs.forEach(function(b){b.addEventListener('click',function(){b.setAttribute('aria-pressed',b.getAttribute('aria-pressed')!=='true');update()})});
  if(hear)hear.addEventListener('click',function(){speechSynthesis.cancel();speechSynthesis.speak(new SpeechSynthesisUtterance(say.textContent))});
  if(out)update();
  var img=document.getElementById('zoom'),note=document.getElementById('note');
  [].forEach.call(document.querySelectorAll('.parts button'),function(b){
    b.addEventListener('click',function(){
      [].forEach.call(b.parentNode.children,function(x){x.setAttribute('aria-pressed',x===b)});
      img.style.setProperty('--o',b.dataset.o);img.style.setProperty('--z',b.dataset.z);note.textContent=b.dataset.note;
    });
  });
  var nav=document.querySelector('.nav'),secs=[].slice.call(document.querySelectorAll('main>section'));
  function tint(){
    var y=nav.getBoundingClientRect().bottom+12,cur=secs[0];
    secs.forEach(function(s){if(s.getBoundingClientRect().top<=y)cur=s});
    nav.dataset.on=['hero','dark','origin','close'].filter(function(c){return cur.classList.contains(c)})[0]||'';
  }
  addEventListener('scroll',tint,{passive:true});addEventListener('resize',tint);tint();
})();
