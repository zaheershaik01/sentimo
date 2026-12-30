import { useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, CheckCircle2 } from 'lucide-react'
import { api } from '../api'
import AuthLayout from './AuthLayout'

const EMPTY = { username: '', email: '', mobile: '', address: '', password: '', confirm: '' }

export default function Register() {
  const [form, setForm] = useState(EMPTY)
  const [error, setError] = useState('')
  const [done, setDone] = useState('')
  const [busy, setBusy] = useState(false)

  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value })

  const submit = async (e) => {
    e.preventDefault()
    setError('')
    if (form.password !== form.confirm) return setError('Passwords do not match')
    setBusy(true)
    try {
      const { confirm, ...body } = form
      const res = await api.register(body)
      setDone(res.message)
      setForm(EMPTY)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  if (done) {
    return (
      <AuthLayout title="You're on the list" subtitle="">
        <div className="success-box">
          <CheckCircle2 size={44} />
          <p>{done}</p>
          <Link to="/login" className="btn btn-primary">Go to sign in</Link>
        </div>
      </AuthLayout>
    )
  }

  return (
    <AuthLayout title="Create your account" subtitle="An admin approves new accounts before first sign-in.">
      <form onSubmit={submit} className="form form-grid">
        <label className="field"><span>Username</span>
          <input required minLength={3} maxLength={50} pattern="[A-Za-z0-9_.\-]+" title="Letters, numbers, dot, dash or underscore" value={form.username} onChange={set('username')} autoComplete="username" /></label>
        <label className="field"><span>Email</span>
          <input required type="email" value={form.email} onChange={set('email')} autoComplete="email" /></label>
        <label className="field"><span>Mobile</span>
          <input required type="tel" minLength={7} maxLength={20} pattern="\+?[0-9 \-]{7,20}" title="Digits only, e.g. 9876543210" value={form.mobile} onChange={set('mobile')} autoComplete="tel" /></label>
        <label className="field"><span>City / address</span>
          <input required value={form.address} onChange={set('address')} autoComplete="address-level2" /></label>
        <label className="field"><span>Password</span>
          <input required type="password" minLength={8} value={form.password} onChange={set('password')} autoComplete="new-password" /></label>
        <label className="field"><span>Confirm password</span>
          <input required type="password" value={form.confirm} onChange={set('confirm')} autoComplete="new-password" /></label>
        {error && <div className="alert alert-error span-2">{error}</div>}
        <button className="btn btn-primary btn-lg btn-block span-2" disabled={busy}>
          {busy ? <span className="spinner spinner-light" /> : <>Create account <ArrowRight size={18} /></>}
        </button>
        <p className="form-foot span-2">Already registered? <Link to="/login">Sign in</Link></p>
      </form>
    </AuthLayout>
  )
}
